"""Score saved two-neutron separation predictions by the N-2 partner's split.

Run from the project root with python -B src/separation_sensitivity.py.
The outside_training group combines validation and test partners. The
both_test group requires both endpoints to be held out from model selection.
Paired chain-bootstrap intervals are computed for these two sensitivity
analyses. The training and validation strata are reported descriptively.
"""

import numpy as np
import pandas as pd

from data_loader import parse_ame2016, parse_ame2020
from spectral_study import COORDS, ROOT, make_splits, paired_interval


RESULTS = ROOT / "results" / "spectral"
COMPARISONS = ["HQNN-order-1", "Fourier-free"]


def partner_roles(predictions: pd.DataFrame) -> pd.DataFrame:
    """Join partner split labels for the actual fit that scored each center."""
    ame16 = parse_ame2016(ROOT / "data" / "mass16.txt")
    ame20 = parse_ame2020(ROOT / "data" / "mass_1.mas20.txt")
    labels = []
    for split in make_splits(ame16, ame20):
        for role, frame in (("train", split.train), ("validation", split.val), ("test", split.test)):
            # Shift partner coordinates to the coordinates of the center.
            labels.append(frame[COORDS].assign(
                N=frame.N + 2, protocol=split.protocol, fold=split.fold, role=role
            ))
    keys = ["protocol", "fold", *COORDS]
    pairs = predictions.loc[predictions.observable == "S2n"].merge(
        pd.concat(labels), on=keys, how="left", validate="many_to_one"
    )
    if pairs.role.isna().any() or not pairs.role.eq("train").equals(pairs.partner_in_fit):
        raise ValueError("Reconstructed partner roles disagree with saved predictions.")
    return pairs


def summarize(pairs: pd.DataFrame) -> pd.DataFrame:
    records = []
    for protocol, rows in pairs.groupby("protocol", sort=False):
        subsets = {
            "training_partner": rows.role.eq("train"),
            "validation_partner": rows.role.eq("validation"),
            "outside_training": rows.role.ne("train"),
            "both_test": rows.role.eq("test"),
        }
        for subset, selected in subsets.items():
            group = rows.loc[selected]
            squared = group[["HQNN", *COMPARISONS]].sub(group.observed, axis=0).pow(2)
            rmse = np.sqrt(squared.mean())
            squared["Z"] = group.Z
            for model in COMPARISONS:
                lower, upper = np.nan, np.nan
                if subset in ("outside_training", "both_test"):
                    lower, upper = paired_interval(squared, model)
                records.append({
                    "protocol": protocol, "subset": subset,
                    "n_pairs": len(group[COORDS].drop_duplicates()),
                    "n_chains": group.Z.nunique(), "model": model,
                    "rmse_hqnn_MeV": rmse["HQNN"], "rmse_model_MeV": rmse[model],
                    "delta_rmse_MeV": rmse[model] - rmse["HQNN"],
                    "ci95_low_MeV": lower, "ci95_high_MeV": upper,
                })
    return pd.DataFrame(records)


if __name__ == "__main__":
    data = pd.read_csv(RESULTS / "predictions.csv")
    summary = summarize(partner_roles(data))
    summary.to_csv(RESULTS / "separation_sensitivity.csv", index=False, float_format="%.9g")
