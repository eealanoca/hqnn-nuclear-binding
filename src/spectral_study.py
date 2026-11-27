"""Train and score the Fourier-intervention study on independent nuclear-mass splits."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from importlib.metadata import version
import json
from pathlib import Path
import platform

import numpy as np
import pandas as pd
from scipy.linalg import cho_factor, cho_solve
from sklearn.metrics.pairwise import rbf_kernel
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler
import torch

from data_loader import LiquidDropModel, build_features, make_extrapolation_split, parse_ame2016, parse_ame2020
from models import HybridQNN, ClassicalMLP, count_parameters
from spectral_models import FreeFourier, ORDERS, SpectralHQNN
from train_eval import predict_torch_model, set_seed, train_torch_model


ROOT = Path(__file__).resolve().parent.parent
EPOCHS = 60
SEEDS = (42, 101, 202)
TARGET = "BE_exp_MeV"
MODELS = {
    "MLP-237": lambda: ClassicalMLP(hidden_dims=(16, 6)),
    "MLP-801": ClassicalMLP,
    "Fourier-free": FreeFourier,
    "HQNN": SpectralHQNN,
    "Fourier-additive": lambda: FreeFourier("additive"),
    "Fourier-even": lambda: FreeFourier("even"),
}
REPORT_MODELS = (
    "LDM", "MLP-237", "MLP-801", "KRR", "Fourier-free",
    "HQNN", "HQNN-order-1", "HQNN-calibrated", "Fourier-additive", "Fourier-even",
)
COORDS = ["Z", "N"]


@dataclass(frozen=True)
class Split:
    protocol: str
    fold: int
    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    reference: pd.DataFrame


def make_splits(ame16: pd.DataFrame, ame20: pd.DataFrame) -> list[Split]:
    splits = []
    for fold, (development, test) in enumerate(KFold(n_splits=5, shuffle=True, random_state=42).split(ame20), 1):
        train, val = train_test_split(development, test_size=0.20, random_state=3100 + fold)
        splits.append(Split("interpolation", fold, ame20.iloc[train], ame20.iloc[val], ame20.iloc[test], ame20))

    development, test = make_extrapolation_split(ame20)
    known = ame20.iloc[development]
    train, val = make_extrapolation_split(known)
    splits.append(Split("neutron_rich", 1, known.iloc[train], known.iloc[val], ame20.iloc[test], ame20))

    # Tune on the neutron-rich edge of the older evaluation only, within each chain.
    eligible = ame16.groupby("Z").filter(lambda chain: len(chain) >= 8)
    val = eligible.groupby("Z", sort=False).tail(3)
    train = ame16.drop(val.index)
    in_ame16 = pd.MultiIndex.from_frame(ame20[COORDS]).isin(pd.MultiIndex.from_frame(ame16[COORDS]))
    splits.append(Split("temporal", 1, train, val, ame20.loc[~in_ame16], ame20))
    return splits


def observable_pairs(centers: pd.DataFrame, reference: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Find each N-2 partner in the specified experimental reference."""
    neighbor_keys = pd.MultiIndex.from_arrays([centers.Z, centers.N - 2], names=COORDS)
    indices = pd.MultiIndex.from_frame(reference[COORDS]).get_indexer(neighbor_keys)
    return np.flatnonzero(indices >= 0), indices[indices >= 0]


def ldm_prediction(model: LiquidDropModel, nuclei: pd.DataFrame) -> np.ndarray:
    return model.predict(nuclei.Z.to_numpy(), nuclei.N.to_numpy())


def rmse(error: np.ndarray) -> float:
    return float(np.sqrt(np.mean(error**2)))


def fit_krr(x: np.ndarray, y: np.ndarray, xv: np.ndarray, yv: np.ndarray, xt: np.ndarray) -> tuple:
    """Select RBF kernel hyperparameters by validation RMSE."""
    scaler = StandardScaler().fit(x)
    x, xv, xt = (scaler.transform(values) for values in (x, xv, xt))
    best = (np.inf, None, None, None)
    for gamma in (0.03, 0.1, 0.3, 1.0):
        kernel = rbf_kernel(x, x, gamma=gamma)
        kv = rbf_kernel(xv, x, gamma=gamma)
        diag = np.diag_indices_from(kernel)
        for alpha in (0.001, 0.01, 0.1):
            regularized = kernel.copy()
            regularized[diag] += alpha
            weights = cho_solve(cho_factor(regularized, overwrite_a=True, check_finite=False), y, check_finite=False)
            error = rmse(yv - kv @ weights)
            if error < best[0]:
                best = (error, gamma, alpha, weights)
    _, gamma, alpha, weights = best
    return rbf_kernel(xt, x, gamma=gamma) @ weights, gamma, alpha


def spectral_prediction(model: SpectralHQNN, x: np.ndarray) -> np.ndarray:
    scaled = torch.tensor(model._x_scaler.transform(x), dtype=torch.float32)
    with torch.no_grad():
        components = model.components(scaled).numpy().astype(np.float64) * model._y_std
    components[:, 0] += model._y_mean
    return components


def fit_attenuation(residual: np.ndarray, components: np.ndarray, left: np.ndarray, right: np.ndarray) -> float:
    """Minimize the sum of binding and two-neutron separation MSEs in validation."""
    low_error = residual - components[:, :2].sum(axis=1)
    high = components[:, 2:].sum(axis=1)
    numerator = np.mean(high * low_error)
    denominator = np.mean(high**2)
    if len(left):
        high_difference = high[left] - high[right]
        numerator += np.mean(high_difference * (low_error[left] - low_error[right]))
        denominator += np.mean(high_difference**2)
    return float(np.clip(numerator / denominator, 0, 1)) if denominator > 0 else 1.0


def evaluate_split(split: Split, seeds: tuple[int, ...], epochs: int) -> tuple[list[pd.DataFrame], list[dict], dict]:
    train, val, test = split.train, split.val, split.test
    train_keys = set(train[COORDS].itertuples(index=False, name=None))
    val_keys = set(val[COORDS].itertuples(index=False, name=None))
    test_keys = set(test[COORDS].itertuples(index=False, name=None))
    assert train_keys.isdisjoint(val_keys) and (train_keys | val_keys).isdisjoint(test_keys)

    left, right = observable_pairs(test, split.reference)
    partners = split.reference.iloc[right]
    evaluation = pd.concat([test, partners], ignore_index=True)
    val_left, val_right = observable_pairs(val, val)
    x, xv, xt = (build_features(frame) for frame in (train, val, evaluation))
    ldm = LiquidDropModel().fit(train.Z.to_numpy(), train.N.to_numpy(), train[TARGET].to_numpy())
    base = ldm_prediction(ldm, evaluation)
    y = train[TARGET].to_numpy() - ldm_prediction(ldm, train)
    yv = val[TARGET].to_numpy() - ldm_prediction(ldm, val)

    krr, gamma, alpha = fit_krr(x, y, xv, yv, xt)
    test_fields = test[COORDS + ["I_asym"]].reset_index(drop=True)
    example = pd.concat(
        [
            test_fields.assign(observable="B", observed=test[TARGET].to_numpy(), partner_in_fit=False),
            test_fields.iloc[left].assign(
                observable="S2n",
                observed=test[TARGET].to_numpy()[left] - partners[TARGET].to_numpy(),
                partner_in_fit=[key in train_keys for key in partners[COORDS].itertuples(index=False, name=None)],
            ),
        ],
        ignore_index=True,
    )
    count = len(test)
    records, fits = [], []
    for seed in seeds:
        predictions = {"LDM": base, "KRR": base + krr}
        fits.append(dict(protocol=split.protocol, fold=split.fold, seed=seed, model="KRR", gamma=gamma, alpha=alpha))
        for name, build in MODELS.items():
            set_seed(seed)
            model = build()
            model, hist, elapsed = train_torch_model(
                model, x, y, xv, yv, epochs=epochs, seed=seed, num_threads=1,
            )
            metadata = dict(
                protocol=split.protocol, fold=split.fold, seed=seed, model=name,
                params=count_parameters(model), best_epoch=min(hist, key=lambda row: row["val_rmse"])["epoch"],
                train_seconds=elapsed,
            )
            if isinstance(model, SpectralHQNN):
                pieces = spectral_prediction(model, xt)
                low = pieces[:, :2].sum(axis=1)
                high = pieces[:, 2:].sum(axis=1)
                attenuation = fit_attenuation(yv, spectral_prediction(model, xv), val_left, val_right)
                predictions.update({
                    "HQNN": base + low + high,
                    "HQNN-order-1": base + low,
                    "HQNN-calibrated": base + low + attenuation * high,
                })
                # Five order contributions are retained to audit the interventions.
                for order in range(5):
                    p = pieces[:, order]
                    example[f"order_{order}"] = np.concatenate([p[:count], p[left] - p[count:]])
                with torch.no_grad():
                    coefficients = model.coefficients().cpu().numpy()
                energies = np.bincount(ORDERS.numpy(), weights=coefficients**2, minlength=5)
                metadata.update(attenuation=attenuation, high_order_power_fraction=float(energies[2:].sum() / energies[1:].sum()))
            else:
                predictions[name] = base + predict_torch_model(model, xt)
            fits.append(metadata)
        frame = example.assign(protocol=split.protocol, fold=split.fold, seed=seed)
        for name, b in predictions.items():
            frame[name] = np.concatenate([b[:count], b[left] - b[count:]])
        records.append(frame)
    info = dict(
        protocol=split.protocol, fold=split.fold, n_train=len(train), n_val=len(val),
        n_test=len(test), n_val_s2n=len(val_left), n_test_s2n=len(left),
        n_test_partner_in_fit=int(example.partner_in_fit.sum()),
    )
    print(f"{split.protocol}/{split.fold}: {len(train)} fit, {len(val)} validation, {len(test)} test, {len(left)} test S2n", flush=True)
    return records, fits, info


def paired_interval(squared: pd.DataFrame, model: str, bootstrap: int = 2000) -> list[float]:
    """Resample entire isotopic chains, pairing models and keeping seeds together."""
    chains = squared.groupby("Z")
    totals = chains[[model, "HQNN"]].sum().to_numpy()
    counts = chains.size().to_numpy()
    rng = np.random.default_rng(761)
    index = rng.integers(0, len(counts), size=(bootstrap, len(counts)))
    draws = np.sqrt(totals[index].sum(axis=1) / counts[index].sum(axis=1)[:, None])
    return np.quantile(draws[:, 0] - draws[:, 1], [0.025, 0.975]).tolist()


def summarize(predictions: pd.DataFrame) -> dict:
    summary = {}
    for (protocol, observable), rows in predictions.groupby(["protocol", "observable"], sort=False):
        error = rows[list(REPORT_MODELS)].subtract(rows.observed, axis=0)
        squared = error**2
        squared["Z"] = rows.Z
        models = {}
        for name in REPORT_MODELS:
            models[name] = {
                "rmse": float(np.sqrt(squared[name].mean())),
                "mae": float(error[name].abs().mean()),
                "delta_rmse_vs_hqnn_ci95": paired_interval(squared, name),
            }
        summary.setdefault(protocol, {})[observable] = {
            "n": int(rows[COORDS].drop_duplicates().shape[0]),
            "n_chains": int(rows.Z.nunique()),
            "models": models,
        }
    return summary


def verify_collocation() -> dict:
    """Check the accelerated network, including gradients, against direct PennyLane."""
    set_seed(42)
    reference = HybridQNN().double()
    model = SpectralHQNN().double()
    model.load_state_dict(reference.state_dict())
    x = torch.randn(128, 7, dtype=torch.float64)
    direct, accelerated = reference(x), model(x)
    direct.sum().backward()
    accelerated.sum().backward()
    output_error = (direct - accelerated).abs().max().item()
    grad_error = max(
        (a.grad - b.grad).abs().max().item() for a, b in zip(reference.parameters(), model.parameters())
    )
    assert output_error < 1e-11 and grad_error < 1e-10
    return dict(max_output_error=output_error, max_gradient_error=grad_error)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "spectral")
    args = parser.parse_args()
    torch.set_num_threads(1)
    ame16 = parse_ame2016(ROOT / "data" / "mass16.txt")
    ame20 = parse_ame2020(ROOT / "data" / "mass_1.mas20.txt")
    for data in (ame16, ame20):
        assert not data.duplicated(COORDS).any() and (data.Z + data.N).equals(data.A)
    equivalence = verify_collocation()
    print(f"Exact collocation check: {equivalence}", flush=True)

    records, fits, splits = [], [], []
    for split in make_splits(ame16, ame20):
        pred, meta, info = evaluate_split(split, SEEDS, EPOCHS)
        records.extend(pred)
        fits.extend(meta)
        splits.append(info)
    predictions = pd.concat(records, ignore_index=True)
    args.output.mkdir(parents=True, exist_ok=True)
    predictions.to_csv(args.output / "predictions.csv", index=False)
    pd.DataFrame(fits).to_csv(args.output / "fits.csv", index=False)
    summary = {
        "dataset": {"AME2016": len(ame16), "AME2020": len(ame20)},
        "seeds": SEEDS, "epochs": EPOCHS, "equivalence": equivalence, "splits": splits,
        "software": {"Python": platform.python_version(), **{
            name: version(name) for name in ("torch", "PennyLane", "numpy", "pandas", "scipy", "scikit-learn")
        }},
        "results": summarize(predictions),
    }
    (args.output / "metrics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
