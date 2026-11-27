"""Export all training, validation, and test coordinates for the published protocols."""

import json

import pandas as pd

from data_loader import parse_ame2016, parse_ame2020
from spectral_study import COORDS, ROOT, make_splits


RESULTS = ROOT / "results" / "spectral"


def partition_manifest(metrics: dict, predictions: pd.DataFrame) -> str:
    older = parse_ame2016(ROOT / "data" / "mass16.txt")
    newer = parse_ame2020(ROOT / "data" / "mass_1.mas20.txt")
    sizes = {(s["protocol"], s["fold"]): s for s in metrics["splits"]}
    targets = predictions.loc[predictions.observable == "B"]
    parts = []
    for split in make_splits(older, newer):
        key = (split.protocol, split.fold)
        actual = targets.loc[(targets.protocol == split.protocol) & (targets.fold == split.fold)]
        if set(actual[COORDS].itertuples(index=False, name=None)) != set(
            split.test[COORDS].itertuples(index=False, name=None)
        ):
            raise ValueError(f"Test membership disagrees with saved predictions for {key}.")
        for role, frame in (("train", split.train), ("val", split.val), ("test", split.test)):
            if len(frame) != sizes[key][f"n_{role}"]:
                raise ValueError(f"{role} count disagrees with saved metrics for {key}.")
            parts.append(frame[COORDS].assign(protocol=split.protocol, fold=split.fold, role=role))
    return pd.concat(parts)[["protocol", "fold", "role", *COORDS]].to_csv(index=False)


if __name__ == "__main__":
    metrics = json.loads((RESULTS / "metrics.json").read_text())
    predictions = pd.read_csv(RESULTS / "predictions.csv", usecols=["protocol", "fold", "observable", *COORDS])
    (RESULTS / "partitions.csv").write_text(partition_manifest(metrics, predictions), encoding="utf-8")
