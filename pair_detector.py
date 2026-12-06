"""Run the expanded classifier and verify the design type against real SEM references."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from detector import read_cells, scenario_probability
from methods_neural import load_predict_neural
from pair_verifier import load_verifier


def expected_risk(matrix, classes, expected, indexes=None):
    labels = pd.Index(classes).get_indexer(expected)
    indexes = np.arange(len(labels)) if indexes is None else np.asarray(indexes)
    risk = np.full(len(labels), np.nan)
    known = labels >= 0
    risk[known] = -matrix[indexes[known], labels[known]]
    return risk


def combined_risk(cnn, verifier, scales):
    return 0.5 * (
        (cnn - scales["cnn"][0]) / scales["cnn"][1]
        + (verifier - scales["pair"][0]) / scales["pair"][1]
    )


def rank_columns(rows, risk, threshold):
    result = rows.copy().reset_index(drop=True)
    valid = np.isfinite(risk)
    result["status"] = np.where(valid, "scored", "unsupported_type")
    result["pair_score"] = risk
    result["pair_flag"] = pd.array(
        [bool(v >= threshold) if ok else None for v, ok in zip(risk, valid)], dtype="boolean"
    )
    result = result.sort_values(
        ["pair_score", "cell_id"], ascending=[False, True], na_position="last", kind="stable"
    ).reset_index(drop=True)
    ranks = pd.Series(np.arange(1, len(result) + 1), dtype="Int64")
    result.insert(0, "rank", ranks.mask(result.status.ne("scored")))
    return result


def detect(images, rows, model_dir, classifier_matrix=None, verifier=None):
    config = json.loads((model_dir / "operating.json").read_text())
    classes = json.loads((model_dir / "classifier" / "classes.json").read_text())
    if classifier_matrix is None:
        classifier_matrix = load_predict_neural(model_dir / "classifier", images, "cell_cnn")[
            "cell_cnn"
        ]
    if verifier is None:
        verifier = load_verifier(model_dir / "pair_expanded")
    if len(classifier_matrix) != len(rows) or classifier_matrix.shape[1] != len(classes):
        raise ValueError("Classifier rows or columns do not match the cohort.")
    if set(classes) != set(verifier.classes):
        raise ValueError("Classifier and reference bank must use the same class vocabulary.")
    encoded = verifier.encode(images)
    predicted = np.asarray(classes)[classifier_matrix.argmax(axis=1)]
    expected = rows.cell_type.to_numpy()
    pair = verifier.score(encoded, expected)
    single = verifier.score(encoded, expected, n_refs=1)
    cnn = expected_risk(classifier_matrix, classes, expected)
    combined = combined_risk(cnn, pair, config["scales"])
    refs = pd.read_csv(model_dir / "pair_expanded" / "templates.csv")
    annotated = rows.copy()
    annotated["predicted_type"] = predicted
    first_template = refs.loc[refs.ref_rank.eq(1)].set_index("cell_type").cell_id
    annotated["candidate_reference_id"] = pd.Series(predicted, index=annotated.index).map(
        first_template
    )
    annotated["first_project_reference_id"] = annotated.cell_type.map(first_template)
    annotated["pair_score_predicted_type"] = verifier.score(encoded, predicted)
    annotated["p_mismatch_scenario_1pct"] = scenario_probability(pair, config["calibration"])
    excluded = json.loads((model_dir / "pair_expanded" / "fit_summary.json").read_text())[
        "no_equal_size_pair_training"
    ]
    annotated["direct_pair_training_possible"] = annotated.cell_type.isin(
        classes
    ) & ~annotated.cell_type.isin(excluded)
    annotated["n_references"] = (
        annotated.cell_type.map(refs.cell_type.value_counts()).fillna(0).astype(int)
    )
    annotated["classifier_expected_risk"] = cnn
    annotated["one_reference_score"] = single
    annotated["combined_score"] = combined
    annotated["combined_flag"] = pd.array(
        [
            bool(x >= config["thresholds"]["expanded_combined"]) if np.isfinite(x) else None
            for x in combined
        ],
        dtype="boolean",
    )
    return rank_columns(annotated, pair, config["thresholds"]["expanded_pair_multi"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path("models/pair_study"))
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--split", default="test", help="test, val, external or all")
    parser.add_argument("--cell-id", help="inspect one physical placement in the selected split")
    parser.add_argument("--functional-only", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("results/pair_study/my_ranking.csv"))
    args = parser.parse_args()
    torch.set_num_threads(3)
    images, rows = read_cells(args.data_dir, "external_" if args.split == "external" else "")
    keep = rows.split.eq(args.split) if args.split != "all" else pd.Series(True, index=rows.index)
    if args.cell_id:
        keep &= rows.cell_id.eq(args.cell_id)
    if args.functional_only:
        keep &= ~rows.cell_type.str.startswith("FILL_")
    if not keep.any():
        raise ValueError("No matching query cells.")
    ranked = detect(images[keep], rows[keep], args.model_dir)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    ranked.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
