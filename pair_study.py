"""Train and evaluate a shared same-size cell verifier on the original and expanded corpus."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from detector import read_cells
from experiment import (
    MAIN_CONFIRMED_FILLER,
    MIN_TRAIN,
    bootstrap_delta,
    calibrate,
    challenge,
    discrimination,
    operating,
    output_json,
    prepare,
    recall_threshold,
)
from methods_neural import load_predict_neural
from pair_detector import combined_risk, detect, expected_risk
from pair_verifier import load_verifier, train_from_files

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
OUT = ROOT / "results/pair_study"
MODELS = ROOT / "models/pair_study"
SEED = 42


def train(expanded):
    name = "pair_expanded" if expanded else "pair_original"
    train_from_files(DATA, MODELS / name, DATA / "expanded" if expanded else None, MIN_TRAIN, SEED)


def dataset():
    main_im, main = read_cells(DATA)
    ext_im, ext = read_cells(DATA, "external_")
    slices = {
        key: (main_im[main.split.eq(key)], main.loc[main.split.eq(key)].reset_index(drop=True))
        for key in ["val", "test"]
    }
    slices["external"] = (ext_im, ext)
    return main, slices


def validation_pairs(main, rows):
    names, geometry, _ = prepare(main)
    y = pd.Index(names).get_indexer(rows.cell_type)
    known = np.flatnonzero(y >= 0)
    indexes, alternatives = challenge(y[known], geometry, names, SEED + 11)
    return known[indexes], np.asarray(names)[alternatives]


def saved_test_pairs(rows):
    source = pd.read_csv(ROOT / "results/paired_test.csv")
    ix = pd.Index(rows.cell_id).get_indexer(source.cell_id)
    if (ix < 0).any() or not np.array_equal(rows.cell_type.to_numpy()[ix], source.cell_type):
        raise ValueError("Primary test pairs changed.")
    return ix, source.counterfactual_type.to_numpy()


def expanded_pairs(rows, vocabulary):
    train = pd.read_csv(DATA / "cells.csv")
    extra = pd.read_csv(DATA / "expanded/train_extra.csv", keep_default_na=False)
    both = pd.concat((train, extra.assign(split="train")), ignore_index=True)
    names, geom, _ = prepare(both)
    if names != list(vocabulary):
        raise ValueError("Geometry class list does not match model classes.")
    y = pd.Index(names).get_indexer(rows.cell_type)
    ix, alt = challenge(y, geom, names, SEED + 17)
    ok = rows.cell_id.to_numpy()[ix] != MAIN_CONFIRMED_FILLER
    return ix[ok], np.asarray(names)[alt[ok]]


def robust_scale(a, b):
    values = np.r_[a, b]
    scale = np.quantile(values, 0.75) - np.quantile(values, 0.25)
    return [float(np.median(values)), float(scale) if scale > 1e-8 else 1.0]


def pair_join(slices, first):
    matrices = {}
    for key, (_, rows) in slices.items():
        if not np.array_equal(first[key + "_ids"], rows.cell_id):
            raise ValueError(f"{key} classifier score IDs do not match.")
        matrices[key] = first[key]
    return matrices


def add_fusion(data, scales):
    data["expanded_combined"] = combined_risk(
        data["expanded_cnn"], data["expanded_pair_multi"], scales
    )
    return data


def make_methods(old_matrix, new_matrix, old_classes, classes, verifiers, encoded, types, ix):
    data = {
        "original_cnn": expected_risk(old_matrix, old_classes, types, ix),
        "expanded_cnn": expected_risk(new_matrix, classes, types, ix),
    }
    for origin in verifiers:
        model = verifiers[origin]
        data[origin + "_pair_single"] = model.score(
            encoded[origin], types, row_indices=ix, n_refs=1
        )
        data[origin + "_pair_multi"] = model.score(encoded[origin], types, row_indices=ix)
    return data


def metrics(method, n, p, threshold, scope):
    known = np.isfinite(n) & np.isfinite(p)
    n, p = n[known], p[known]
    if not len(n):
        raise ValueError(f"No supported pairs for {method}.")
    return {
        "cohort": scope,
        "method": method,
        "eligible": len(known),
        **operating(n, p, threshold),
        **discrimination(n, p),
        "fp_at_test90": operating(n, p, recall_threshold(p))["fp"],
        "threshold_val": threshold,
    }


def evaluate():
    OUT.mkdir(exist_ok=True, parents=True)
    main, slices = dataset()
    old_config = json.loads((ROOT / "models/detector.json").read_text())
    old_classes = old_config["classes"]
    with np.load(OUT / "classifier_scores.npz", allow_pickle=False) as first:
        classes = first["classes"].tolist()
        matrices = pair_join(slices, first)
    models = {k: load_verifier(MODELS / ("pair_" + k)) for k in ["original", "expanded"]}
    for origin, vocab in [("original", old_classes), ("expanded", classes)]:
        if set(vocab) != set(models[origin].classes):
            raise ValueError(f"Inconsistent {origin} model vocabulary.")
    sets = {
        "original_val": ("val", validation_pairs(main, slices["val"][1])),
        "original_test": ("test", saved_test_pairs(slices["test"][1])),
        "expanded_test": ("test", expanded_pairs(slices["test"][1], classes)),
    }
    calculated = {}
    per_cell = {}
    for split, (images, rows) in slices.items():
        old_cnn = load_predict_neural(ROOT / "models", images, "cell_cnn")["cell_cnn"]
        enc = {name: model.encode(images) for name, model in models.items()}

        def score(types, ix):
            return make_methods(
                old_cnn, matrices[split], old_classes, classes, models, enc, types, ix
            )

        per_cell[split] = score(rows.cell_type.to_numpy(), np.arange(len(rows)))
        for name, (chunk, (ix, alternatives)) in sets.items():
            if chunk != split:
                continue
            nominal = {m: r[ix] for m, r in per_cell[split].items()}
            calculated[name] = (nominal, score(alternatives, ix))
    vn, vp = calculated["original_val"]
    # Fixed equal weight, both input scales estimated only on the common validation pairs.
    scales = {
        alias: robust_scale(vn[k], vp[k])
        for alias, k in [("cnn", "expanded_cnn"), ("pair", "expanded_pair_multi")]
    }
    for n, p in calculated.values():
        add_fusion(n, scales)
        add_fusion(p, scales)
    for data in per_cell.values():
        add_fusion(data, scales)
    if not all(np.isfinite(v).all() for v in vp.values()):
        raise ValueError("All methods must cover every original validation pair.")
    thresholds = {k: recall_threshold(v) for k, v in vp.items()}
    if not np.isclose(thresholds["original_cnn"], old_config["threshold"], atol=2e-5):
        raise ValueError("Original validation threshold was not reproduced.")
    thresholds["original_cnn"] = old_config["threshold"]
    config = {
        "seed": SEED,
        "primary_method": "expanded_pair_multi",
        "references_per_type_max": 8,
        "target_validation_recall": 0.9,
        "thresholds": thresholds,
        "scales": scales,
        "calibration": calibrate(vn["expanded_pair_multi"], vp["expanded_pair_multi"]),
        "fusion": "Unweighted mean of the CNN and pair risks after median/IQR scaling on the common validation pairs.",
    }
    output_json(MODELS / "operating.json", config)
    comparison = []
    for scope, (n, p) in calculated.items():
        for k, t in thresholds.items():
            comparison.append(metrics(k, n[k], p[k], t, scope))
        split, (ix, alt) = sets[scope]
        table = (
            slices[split][1]
            .iloc[ix][["cell_id", "tile", "cell_type", "width_um", "height_um"]]
            .copy()
        )
        table["counterfactual_type"] = alt
        for k in thresholds:
            table[k + "_original"] = n[k]
            table[k + "_counterfactual"] = p[k]
        table.to_csv(
            OUT / (scope + "_pairs.csv.gz"), index=False, compression={"method": "gzip", "mtime": 0}
        )
    # Isolate pairs that specifically exercise the newly supported vocabulary.
    ex_ix, ex_alt = sets["expanded_test"][1]
    ex_orig = slices["test"][1].cell_type.to_numpy()[ex_ix]
    new_pair = ~np.isin(ex_orig, old_classes) | ~np.isin(ex_alt, old_classes)
    if new_pair.any():
        nn, pp = calculated["expanded_test"]
        for key, threshold in thresholds.items():
            if key.startswith("expanded_"):
                comparison.append(
                    metrics(key, nn[key][new_pair], pp[key][new_pair], threshold, "new_types_only")
                )
    pd.DataFrame(comparison).to_csv(OUT / "controlled_comparison.csv", index=False)

    # Native ChipSuite covers a smaller, preselected set of functional pairs.
    # Join both the physical position and its exact simulated type assignment.
    old_audit = pd.read_csv(OUT / "original_test_pairs.csv.gz", float_precision="round_trip")
    native_test = pd.read_csv(ROOT / "results/chipsuite_native.csv").query('split == "test"')
    native_pairs = old_audit.merge(
        native_test[["cell_id", "counterfactual_type", "risk_nominal", "risk_counterfactual"]],
        on=["cell_id", "counterfactual_type"],
        validate="one_to_one",
    )
    if len(native_pairs) != len(native_test):
        raise ValueError("Native counterfactual cases do not match the fixed test set.")
    native_comparison = [
        metrics(
            k,
            native_pairs[k + "_original"].to_numpy(),
            native_pairs[k + "_counterfactual"].to_numpy(),
            t,
            "native_functional_test",
        )
        for k, t in thresholds.items()
    ]
    native_comparison.append(
        metrics(
            "chipsuite_published",
            native_pairs.risk_nominal.to_numpy(),
            native_pairs.risk_counterfactual.to_numpy(),
            np.nextafter(1.0, np.inf),
            "native_functional_test",
        )
    )
    pd.DataFrame(native_comparison).to_csv(OUT / "native_test_comparison.csv", index=False)

    # External six positives. Intersect the prior cohort with the published ChipSuite baseline,
    # then report full independent coverage for each method separately.
    ext = slices["external"][1].copy()
    f = ~ext.cell_type.str.startswith("FILL_")
    physical = ext.loc[f, ["cell_id", "tile", "cell_type", "is_known_functional_change"]].copy()
    ix = np.flatnonzero(f)
    for k in thresholds:
        physical[k] = per_cell["external"][k][ix]
    native = pd.read_csv(ROOT / "results/chipsuite_physical.csv").set_index("cell_id")
    physical["chipsuite_published"] = native.risk_nominal.reindex(physical.cell_id).to_numpy()
    metric_rows = []
    all_methods = [*thresholds, "chipsuite_published"]
    in_common = physical[all_methods].notna().all(axis=1)
    for key in all_methods:
        for scope, ok in [("common", in_common), ("all_supported", physical[key].notna())]:
            r = physical.loc[ok, key].to_numpy()
            truth = physical.loc[ok, "is_known_functional_change"].to_numpy(dtype=bool)
            flagged = r > 1 if key == "chipsuite_published" else r >= thresholds[key]
            if truth.sum() != 6:
                raise ValueError(
                    "Missing published functional replacement from external benchmark."
                )
            metric_rows.append(
                {
                    "cohort": scope,
                    "method": key,
                    "positive": int(truth.sum()),
                    "negative": int((~truth).sum()),
                    "tp": int(flagged[truth].sum()),
                    "fp": int(flagged[~truth].sum()),
                    "auroc": roc_auc_score(truth, r),
                    "fp_at_all_six": int((r[~truth] >= r[truth].min()).sum()),
                }
            )
    physical["in_common"] = in_common
    physical.to_csv(OUT / "functional_scores.csv", index=False)
    pd.DataFrame(metric_rows).to_csv(OUT / "functional_comparison.csv", index=False)
    for split in ["test", "external"]:
        images, rows = slices[split]
        ranking = detect(
            images, rows, MODELS, classifier_matrix=matrices[split], verifier=models["expanded"]
        )
        ranking.to_csv(OUT / ("ranking_" + split + ".csv"), index=False)
    true_cases = physical[physical.is_known_functional_change.eq(1)].copy()
    for k in thresholds:
        true_cases[k + "_flag"] = true_cases[k] >= thresholds[k]
    true_cases.to_csv(OUT / "published_six.csv", index=False)

    extra = pd.read_csv(DATA / "expanded/train_extra.csv", keep_default_na=False)
    original_train = main[main.split.eq("train")]
    expanded_train = pd.concat((original_train, extra), ignore_index=True)
    by_type = (
        pd.DataFrame(
            {
                "n_old_train": original_train.cell_type.value_counts(),
                "n_extra": extra.cell_type.value_counts(),
                "n_expanded_train": expanded_train.cell_type.value_counts(),
                "train_fields": expanded_train.groupby("cell_type").tile.nunique(),
            }
        )
        .fillna(0)
        .astype(int)
    )
    by_type["old_refs"] = (
        models["original"].templates.cell_type.value_counts().reindex(by_type.index, fill_value=0)
    )
    by_type["expanded_refs"] = (
        models["expanded"].templates.cell_type.value_counts().reindex(by_type.index, fill_value=0)
    )
    unsampled = json.loads((MODELS / "pair_expanded/fit_summary.json").read_text())[
        "no_equal_size_pair_training"
    ]
    by_type["direct_pair_training_possible"] = (by_type.expanded_refs > 0) & ~by_type.index.isin(
        unsampled
    )
    by_type.sort_index().to_csv(OUT / "class_inventory.csv", index_label="cell_type")
    roi = slices["test"][1]
    recognized = roi.cell_type.isin(classes) & roi.cell_id.ne(MAIN_CONFIRMED_FILLER)
    classified = np.asarray(classes)[matrices["test"].argmax(axis=1)]
    true_y = roi.loc[recognized, "cell_type"]
    confusion = pd.crosstab(
        true_y, classified[recognized], rownames=["project_type"], colnames=["predicted_type"]
    ).reindex(index=classes, columns=classes, fill_value=0)
    confusion.to_csv(OUT / "classifier_confusion.csv")
    known_old = roi.cell_type.isin(old_classes) & roi.cell_id.ne(MAIN_CONFIRMED_FILLER)
    coverage = {
        "training_old": int(main.split.eq("train").sum()),
        "training_extra": len(
            pd.read_csv(DATA / "expanded/train_extra.csv", keep_default_na=False)
        ),
        "classes_old": len(old_classes),
        "classes_expanded": len(classes),
        "test_count": len(roi),
        "test_scored": int(roi.cell_type.isin(classes).sum()),
        "test_scored_old": int(roi.cell_type.isin(old_classes).sum()),
        "accuracy_expanded": accuracy_score(true_y, classified[recognized]),
        "macro_f1_expanded": f1_score(
            true_y,
            classified[recognized],
            labels=np.unique(true_y),
            average="macro",
            zero_division=0,
        ),
        "accuracy_expanded_old_cohort": accuracy_score(
            roi.loc[known_old, "cell_type"], classified[known_old]
        ),
        "expanded_test_pairs": len(sets["expanded_test"][1][0]),
        "original_test_pairs": len(sets["original_test"][1][0]),
    }
    filler_row = np.flatnonzero(roi.cell_id.eq(MAIN_CONFIRMED_FILLER)).item()
    filler = []
    for k, risks in per_cell["test"].items():
        value = risks[filler_row]
        filler.append(
            {
                "method": k,
                "cell_id": MAIN_CONFIRMED_FILLER,
                "supported": bool(np.isfinite(value)),
                "score": value,
                "flag": bool(value >= thresholds[k]) if np.isfinite(value) else None,
            }
        )
    pd.DataFrame(filler).to_csv(OUT / "published_filler.csv", index=False)
    # The published filler demonstration has an entirely different target and denominator.
    # Compare against both historical filler-specific detectors only on shared scored cells.
    demo = pd.read_csv(ROOT / "results/filler_binary_demo.csv").query('status == "scored"').copy()
    demo_ix = pd.Index(roi.cell_id).get_indexer(demo.cell_id)
    if (demo_ix < 0).any():
        raise ValueError("A published demo crop is missing from the held-out fields.")
    new_keys = ["expanded_cnn", "expanded_pair_single", "expanded_pair_multi", "expanded_combined"]
    ok = np.logical_and.reduce([np.isfinite(per_cell["test"][k][demo_ix]) for k in new_keys])
    demo = demo[ok]
    truth = demo.confirmed_change.to_numpy(dtype=bool)
    if truth.sum() != 1:
        raise ValueError("The published filler was not covered on the shared demo subset.")
    flags = {k: per_cell["test"][k][demo_ix][ok] >= thresholds[k] for k in new_keys}
    flags["original_binary_cnn"] = demo.cnn_flag.to_numpy(dtype=bool)
    flags["chipsuite_fill"] = demo.chipsuite_flag.to_numpy(dtype=bool)
    filler_comparison = [
        {
            "method": k,
            "eligible": len(demo),
            "positives": int(truth.sum()),
            "negatives": int((~truth).sum()),
            "tp": int(v[truth].sum()),
            "fp": int(v[~truth].sum()),
        }
        for k, v in flags.items()
    ]
    pd.DataFrame(filler_comparison).to_csv(OUT / "filler_demo_comparison.csv", index=False)

    n, p = calculated["original_test"]
    pairs_idx = sets["original_test"][1][0]
    for k in n:
        if not np.isfinite(np.r_[n[k], p[k]]).all():
            raise ValueError("Common test pairs must be supported by all methods.")
    delta = bootstrap_delta(
        roi.tile.to_numpy()[pairs_idx],
        (n["expanded_pair_multi"], p["expanded_pair_multi"]),
        (n["expanded_cnn"], p["expanded_cnn"]),
        SEED + 31,
    )
    output_json(
        OUT / "summary.json",
        dict(
            coverage=coverage,
            validation_pairs=len(vn["original_cnn"]),
            matched90_delta_pair_minus_cnn=delta,
        ),
    )
    print(
        pd.DataFrame(metric_rows)
        .query('cohort=="common"')[["method", "tp", "fp", "negative"]]
        .to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["train-original", "train-expanded", "evaluate"])
    args = parser.parse_args()
    torch.set_num_threads(3)
    if args.action == "evaluate":
        evaluate()
    else:
        train(args.action == "train-expanded")
