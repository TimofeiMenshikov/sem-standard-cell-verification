"""Rank physical cells against their GDS labels using a trained SEM classifier."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit
from methods_neural import load_predict_neural


def read_cells(data_dir, prefix=""):
    with np.load(data_dir / f"{prefix}cells.npz", allow_pickle=False) as archive:
        images = archive["images"]
    rows = pd.read_csv(data_dir / f"{prefix}cells.csv", dtype={"cell_id": str, "cell_type": str})
    if not np.array_equal(rows["row_id"], np.arange(len(images))) or rows.cell_id.duplicated().any():
        raise ValueError("CSV row_id must match image order and cell_id must be unique.")
    if images.ndim != 3 or images.dtype != np.uint8:
        raise ValueError("Expected grayscale uint8 crops, N x H x W.")
    return images, rows


def scenario_probability(scores, calibration):
    standardized = (scores - calibration["center"]) / calibration["scale"]
    return expit(calibration["intercept"] + calibration["slope"] * standardized)


def rank_cells(rows, scores, config):
    names = np.asarray(config["classes"])
    expected = pd.Index(names).get_indexer(rows.cell_type)
    supported = expected >= 0
    if scores.shape != (len(rows), len(names)) or not np.isfinite(scores).all():
        raise ValueError("Invalid classifier output.")
    ranked = rows.copy()
    ranked["status"] = np.where(supported, "scored", "unsupported_type")
    ranked["predicted_type"] = names[scores.argmax(axis=1)]
    raw = np.full(len(rows), np.nan)
    raw[supported] = -scores[np.flatnonzero(supported), expected[supported]]
    ranked["mismatch_score"] = raw
    ranked["p_mismatch_scenario"] = scenario_probability(raw, config["calibration"])
    ranked["flag"] = pd.array(raw >= config["threshold"], dtype="boolean")
    ranked.loc[~supported, ["predicted_type", "flag"]] = pd.NA
    ranked = ranked.sort_values(["mismatch_score", "cell_id"], ascending=[False, True],
                                na_position="last", kind="stable").reset_index(drop=True)
    ranked["rank"] = pd.array(np.arange(1, len(ranked) + 1), dtype="Int64")
    ranked.loc[ranked.status != "scored", "rank"] = pd.NA
    return ranked[["rank", "status", "cell_id", "cell_type", "predicted_type",
                   "mismatch_score", "p_mismatch_scenario", "flag",
                   *[c for c in rows if c not in {"cell_id", "cell_type"}]]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--model-dir", type=Path, default=Path("models"))
    parser.add_argument("--split", default="test", help="split name, or all")
    parser.add_argument("--functional-only", action="store_true", help="skip GDS fillers when auditing functional replacements")
    parser.add_argument("--output", type=Path, default=Path("results/suspects.csv"))
    args = parser.parse_args()
    config = json.loads((args.model_dir / "detector.json").read_text())
    images, rows = read_cells(args.data_dir, "external_" if args.split == "external" else "")
    if args.split != "all":
        keep = (rows.split == args.split).to_numpy()
        if not keep.any():
            raise ValueError(f"No records in split {args.split}")
        images, rows = images[keep], rows[keep]
    if args.functional_only:
        keep = ~rows.cell_type.str.contains("FILL_", regex=False).to_numpy()
        if not keep.any():
            raise ValueError("No functional cells selected.")
        images, rows = images[keep], rows[keep]
    name = config["method"]
    scores = load_predict_neural(args.model_dir, images, name)[name]
    ranked = rank_cells(rows, scores, config)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    ranked.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
