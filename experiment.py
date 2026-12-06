"""Train and compare cell verifiers on spatially held-out 90 nm SEM fields."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy.special import logit
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score
from threadpoolctl import threadpool_limits

from detector import read_cells, rank_cells
from methods_classical import fit_predict_classical
from methods_neural import MODEL_NAMES, fit_predict_neural

BASELINE = "template_sqdiff_shift"
TARGET_RECALL = 0.90
SCENARIO_PRIOR = 0.01
MIN_TRAIN = 10
# Exact registration of Appendix A.1 to a main-test tile (data/confirmed_cases.csv).
MAIN_CONFIRMED_FILLER = "90-283878"


def output_json(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def prepare(rows):
    if set(rows.split) != {"train", "val", "test"} or rows.groupby("tile").split.nunique().max() != 1:
        raise ValueError("Expected three splits with disjoint tiles.")
    train = rows[rows.split == "train"]
    counts = train.cell_type.value_counts()
    classes = sorted(counts[counts >= MIN_TRAIN].index)
    # Use integer nm to group published GDS dimensions without float noise.
    geometry = train[train.cell_type.isin(classes)].copy()
    for col in ["width_um", "height_um"]:
        geometry[col] = (geometry[col] * 1000).round().astype(int)
    geometry = geometry[["cell_type", "width_um", "height_um"]].drop_duplicates()
    if geometry.cell_type.duplicated().any():
        raise ValueError("Multiple geometries per class. Check GDS orientation normalization.")
    geometry = geometry.set_index("cell_type").loc[classes]
    labels = pd.Index(classes).get_indexer(rows.cell_type)
    return classes, geometry.to_numpy(), labels


def challenge(labels, geometry, classes, seed, functional_only=False):
    """One uniformly chosen distinct, equal-size reference per eligible physical crop."""
    rng = np.random.default_rng(seed)
    options = []
    is_functional = np.array(["FILL_" not in name.upper() for name in classes])
    for index, size in enumerate(geometry):
        valid = np.all(geometry == size, axis=1)
        valid[index] = False
        if functional_only:
            valid &= is_functional & is_functional[index]
        options.append(np.flatnonzero(valid))
    rows, alternatives = [], []
    for row, label in enumerate(labels):
        if label >= 0 and len(options[label]):
            rows.append(row)
            alternatives.append(rng.choice(options[label]))
    return np.asarray(rows, dtype=int), np.asarray(alternatives, dtype=int)


def paired_scores(matrix, labels, pairs):
    rows, alternate = pairs
    return -matrix[rows, labels[rows]].astype(float), -matrix[rows, alternate].astype(float)


def recall_threshold(scores):
    ordered = np.sort(scores)[::-1]
    return float(ordered[math.ceil(TARGET_RECALL * len(ordered)) - 1])


def operating(negative, positive, threshold):
    fp, tp = int((negative >= threshold).sum()), int((positive >= threshold).sum())
    return {"fp": fp, "tp": tp, "n_pairs": len(positive), "fpr": fp / len(negative),
            "recall": tp / len(positive)}


def discrimination(negative, positive):
    truth = np.repeat([0, 1], [len(negative), len(positive)])
    risk = np.r_[negative, positive]
    return {"auroc": roc_auc_score(truth, risk), "ap_balanced": average_precision_score(truth, risk)}


def calibrate(negative, positive):
    raw = np.r_[negative, positive]
    center, scale = float(raw.mean()), float(raw.std()) or 1.0
    labels = np.repeat([0, 1], [len(negative), len(positive)])
    fit = LogisticRegression(C=1.0, max_iter=500).fit(((raw - center) / scale)[:, None], labels)
    # Both validation labels are equally frequent by design. Shift the odds to
    # a stated scenario prevalence, never estimated from the nominal chip.
    slope = float(fit.coef_[0, 0])
    intercept = float(fit.intercept_[0])
    if slope <= 0:
        slope, intercept = 0.0, 0.0
    return {"center": center, "scale": scale, "slope": slope,
            "intercept": intercept + float(logit(SCENARIO_PRIOR)), "prior": SCENARIO_PRIOR}


def bootstrap_delta(index, a, b, seed):
    # Paired tile bootstrap. Each draw uses identical fields for both detectors,
    # original and counterfactual observations stay together.
    tiles = np.unique(index)
    positions = [np.flatnonzero(index == tile) for tile in tiles]
    rng = np.random.default_rng(seed)
    def delta(rows):
        return float(np.mean(a[0][rows] >= recall_threshold(a[1][rows])) -
                     np.mean(b[0][rows] >= recall_threshold(b[1][rows])))
    draws = []
    for _ in range(1000):
        sampled = rng.integers(len(tiles), size=len(tiles))
        draws.append(delta(np.concatenate([positions[i] for i in sampled])))
    return {"delta_fpr": delta(np.arange(len(index))), "low": float(np.quantile(draws, 0.025)),
            "high": float(np.quantile(draws, 0.975)), "tiles": len(tiles), "replicates": len(draws)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    out, models = args.results, args.models
    out.mkdir(exist_ok=True, parents=True)
    models.mkdir(exist_ok=True, parents=True)
    images, rows = read_cells(args.data_dir)
    classes, geometry, labels = prepare(rows)
    train = np.flatnonzero((rows.split == "train") & (labels >= 0))
    val = np.flatnonzero((rows.split == "val") & (labels >= 0))
    test = np.flatnonzero(rows.split == "test")
    query = np.r_[val, test]
    yv, yt = labels[val], labels[test]
    val_pairs = challenge(yv, geometry, classes, args.seed + 11)
    test_pairs = challenge(yt, geometry, classes, args.seed + 17)
    # Discard the verified mismatch from the nominal controls and type-recognition metrics.
    test_nominal = rows.iloc[test].cell_id.ne(MAIN_CONFIRMED_FILLER).to_numpy()
    if test_nominal.all():
        raise ValueError("The published filler case is missing from this split.")
    keep_pair = test_nominal[test_pairs[0]]
    test_pairs = tuple(v[keep_pair] for v in test_pairs)
    functional_pairs = challenge(yt, geometry, classes, args.seed + 23, True)
    if not len(val_pairs[0]) or not len(test_pairs[0]):
        raise ValueError("No validation/test pairs of identical GDS dimensions.")
    print(f"{len(classes)} classes, {len(train)} train, {len(val)} validation, {len(test)} test", flush=True)
    external_images, external = read_cells(args.data_dir, "external_")
    if set(rows.cell_id) & set(external.cell_id) or set(rows.tile) & set(external.tile):
        raise ValueError("External verification overlaps the primary split.")
    external_labels = pd.Index(classes).get_indexer(external.cell_type)
    external_truth = external.is_known_functional_change.eq(1).to_numpy()
    external_f = ~external.cell_type.str.contains("FILL_", regex=False).to_numpy()
    if external_truth.sum() != 6 or not external_f[external_truth].all():
        raise ValueError("External case reconciliation failed.")
    common = (images[train], labels[train], images[val], yv, np.concatenate([images[query], external_images]))
    torch.set_num_threads(3)
    with threadpool_limits(limits=3):
        scores = fit_predict_classical(*common, seed=args.seed)
        print(f"Finished {len(scores)} classical methods", flush=True)
        scores.update(fit_predict_neural(*common, seed=args.seed, model_dir=models))
    summary, calibrations, paired, validation_fpr = [], {}, {}, {}
    # Select the deployed network and thresholds using validation data only.
    for name, matrix in scores.items():
        if matrix.shape != (len(query) + len(external), len(classes)) or not np.isfinite(matrix).all():
            raise ValueError(f"Invalid scores for {name}.")
        vneg, vpos = paired_scores(matrix[:len(val)], yv, val_pairs)
        threshold = recall_threshold(vpos)
        validation_fpr[name] = operating(vneg, vpos, threshold)["fpr"]
        calibrations[name] = {"threshold": threshold, "calibration": calibrate(vneg, vpos)}
    selected = min(MODEL_NAMES, key=lambda name: (validation_fpr[name], name))
    selected_config = {"method": selected, "classes": classes, "input_hw": list(images.shape[1:]),
                       **calibrations[selected]}
    output_json(models / "detector.json", selected_config)
    functional = []
    for name, matrix in scores.items():
        tm = matrix[len(val):len(query)]
        neg, pos = paired_scores(tm, yt, test_pairs)
        paired[name] = (neg, pos)
        known = (yt >= 0) & test_nominal
        pred = tm.argmax(axis=1)[known]
        threshold = calibrations[name]["threshold"]
        primary = operating(neg, pos, threshold)
        matched = operating(neg, pos, recall_threshold(pos))
        summary.append({"method": name, "accuracy": accuracy_score(yt[known], pred),
                        "macro_f1": f1_score(yt[known], pred, average="macro", zero_division=0,
                                             labels=np.unique(yt[known])),
                        **discrimination(neg, pos), **primary, "threshold_val": threshold,
                        "val_fpr": validation_fpr[name], "fp_at_90": matched["fp"],
                        "fpr_at_90": matched["fpr"], "recall_at_90": matched["recall"]})
        if len(functional_pairs[0]):
            fn, fp = paired_scores(tm, yt, functional_pairs)
            functional.append({"method": name, **discrimination(fn, fp), **operating(fn, fp, threshold)})
    metrics = pd.DataFrame(summary)
    metrics.to_csv(out / "comparison.csv", index=False)
    pd.DataFrame(functional).to_csv(out / "functional_only.csv", index=False)
    external_table = external[["cell_id", "tile", "cell_type", "is_known_functional_change"]].copy()
    physical_metrics = []
    for name, matrix in scores.items():
        em = matrix[len(query):]
        covered = (external_labels >= 0) & external_f
        risk = np.full(len(external), np.nan)
        risk[covered] = -em[np.flatnonzero(covered), external_labels[covered]]
        external_table[name] = risk
        positive = external_truth & covered
        negative = ~external_truth & covered
        threshold = calibrations[name]["threshold"]
        alarm = risk >= threshold
        physical_metrics.append({"method": name, "positives": int(external_truth.sum()),
                                 "positives_scored": int(positive.sum()), "tp": int((alarm & positive).sum()),
                                 "fn_scored": int((~alarm & positive).sum()), "negatives_scored": int(negative.sum()),
                                 "fp": int((alarm & negative).sum()), "fpr": float(alarm[negative].mean()),
                                 "recall_all_6": (alarm & positive).sum() / external_truth.sum(),
                                 "auroc": roc_auc_score(external_truth[covered], risk[covered]),
                                 "average_precision": average_precision_score(external_truth[covered], risk[covered])})
    pd.DataFrame(physical_metrics).to_csv(out / "confirmed_comparison.csv", index=False)
    external_table[external_f].to_csv(out / "confirmed_scores.csv", index=False)
    physical_rank = rank_cells(external[external_f], scores[selected][len(query):][external_f], selected_config)
    physical_rank.to_csv(out / "confirmed_ranking.csv", index=False)
    external_info = {"total": len(external), "functional": int(external_f.sum()),
                     "functional_scored": int(((external_labels >= 0) & external_f).sum()),
                     "n_tiles": int(external.tile.nunique())}
    ts = rows.iloc[test].reset_index(drop=True)
    test_matrix = scores[selected][len(val):len(query)]
    ranked = rank_cells(ts, test_matrix, selected_config)
    ranked.to_csv(out / "suspects.csv", index=False)
    known = (yt >= 0) & test_nominal
    predicted_labels = np.array(classes)[test_matrix.argmax(axis=1)]
    confusion = pd.crosstab(ts.cell_type[known], predicted_labels[known],
                            rownames=["project_type"], colnames=["predicted_type"])
    confusion = confusion.reindex(index=classes, columns=classes, fill_value=0)
    confusion.to_csv(out / "confusion_matrix.csv")
    pairs = []
    for i, ca in enumerate(classes):
        for cb in classes[i + 1:]:
            ab, ba = int(confusion.loc[ca, cb]), int(confusion.loc[cb, ca])
            if ab + ba:
                support_a, support_b = int(confusion.loc[ca].sum()), int(confusion.loc[cb].sum())
                pairs.append({"type_a": ca, "type_b": cb, "a_predicted_b": ab, "b_predicted_a": ba,
                              "support_a": support_a, "support_b": support_b, "errors": ab + ba})
    pairs.sort(key=lambda pair: -pair["errors"])
    size_lookup = {name: tuple(size) for name, size in zip(classes, geometry)}
    for pair in pairs:
        pair["same_gds_size"] = size_lookup[pair["type_a"]] == size_lookup[pair["type_b"]]
    pd.DataFrame(pairs, columns=["type_a", "type_b", "a_predicted_b", "b_predicted_a",
                                "support_a", "support_b", "errors", "same_gds_size"]).to_csv(
                                    out / "confused_pairs.csv", index=False)
    ix, alternative = test_pairs
    audit = ts.iloc[ix][["cell_id", "tile", "cell_type", "width_um", "height_um"]].copy()
    audit["counterfactual_type"] = np.array(classes)[alternative]
    for name, (neg, pos) in paired.items():
        audit[name + "_original"] = neg
        audit[name + "_counterfactual"] = pos
    audit.to_csv(out / "paired_test.csv", index=False)
    tile_groups = ts.tile.to_numpy()[ix]
    counts = pd.crosstab(rows.cell_type, rows.split)
    counts["trained"] = counts.index.isin(classes)
    counts.to_csv(out / "class_counts.csv")
    stats = {"external": external_info, "seed": args.seed, "min_train": MIN_TRAIN, "target_recall": TARGET_RECALL,
             "scenario_prior": SCENARIO_PRIOR, "n_cells": len(rows), "classes": len(classes),
             "all_classes": int(rows.cell_type.nunique()), "trained_rows": len(train),
             "split_counts": rows.split.value_counts().to_dict(),
             "tiles": rows.groupby("split").tile.nunique().to_dict(),
             "n_validation_scored": len(val), "n_test_scored": int((yt >= 0).sum()), "n_test_recognition": int(known.sum()),
             "n_test_trained_types_present": int(len(np.unique(yt[known]))),
             "n_validation_pairs": len(val_pairs[0]), "n_test_pairs": len(ix),
             "n_test_functional_pairs": len(functional_pairs[0]), "selected": selected,
             "baseline": BASELINE,
             "matched_bootstrap": bootstrap_delta(tile_groups, paired[selected], paired[BASELINE], args.seed + 31)}
    filler_idx = int(np.flatnonzero(~test_nominal)[0])
    observations = []
    for name, matrix in scores.items():
        ntest = matrix[len(val):len(query)]
        ix_known = np.flatnonzero(yt >= 0)
        risk = -ntest[ix_known, yt[ix_known]]
        item = {"method": name, "cell_id": MAIN_CONFIRMED_FILLER, "ranked": len(risk),
                "status": "unsupported_type", "score": None, "flag": None, "rank_min": None, "rank_max": None}
        if yt[filler_idx] >= 0:
            case_score = float(-ntest[filler_idx, yt[filler_idx]])
            item.update(status="scored", score=case_score, flag=case_score >= calibrations[name]["threshold"],
                        rank_min=int(1 + (risk > case_score).sum()), rank_max=int((risk >= case_score).sum()))
        observations.append(item)
    pd.DataFrame(observations).to_csv(out / "confirmed_filler.csv", index=False)
    output_json(out / "summary.json", stats)
    print(metrics[["method", "accuracy", "macro_f1", "fpr", "recall", "fpr_at_90"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
