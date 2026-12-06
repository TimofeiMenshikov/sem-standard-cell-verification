"""ROC, PR and frozen operating points on held-out UO/R180 cells.

The main population combines both disjoint lists of test instances. The original
35-cell results are recorded separately. NPZ arrays use sklearn's native order,
keyed by <method>__fpr, __tpr, __roc_thresholds, __precision, __recall and
__pr_thresholds. These sweep thresholds use score >= threshold. Each archived
working decision instead uses its model's original strict score > threshold.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

ROOT = Path(__file__).resolve().parents[1]
ELEMENT = ROOT / "results/element_study"
UO = ROOT / "results/uo_study"
OUT = ROOT / "results/curve_study"


def read_evaluation():
    cells = pd.read_csv(ELEMENT / "cell_scores.csv")
    cells = cells[cells.split.isin(["test", "extra"])].set_index("cell_id")
    model = json.loads((ELEMENT / "geometry_model.json").read_text())
    limits = model["limits"]
    if not cells.index.is_unique:
        raise ValueError("Duplicate physical cell in the held-out contact cohort")
    if cells.groupby("split").size().to_dict() != {"extra": 26, "test": 35}:
        raise ValueError("Unexpected sizes of the two test splits")
    positives = cells.index[cells.known_change.eq(1)].tolist()
    if positives != ["90-330522"] or cells.at[positives[0], "split"] != "test":
        raise ValueError("Unexpected confirmed substitution in the contact test")
    counts = cells.missing.gt(limits["missing"]) | cells.extra.gt(limits["extra"])
    np.testing.assert_array_equal(counts, cells.presence_alarm.astype(bool))
    if counts.any():
        raise ValueError(
            "Presence branch active; a positional score alone cannot represent this cohort"
        )
    native = pd.read_csv(UO / "resolution_per_cell.csv")
    native = native.query("template_policy == 'frozen' and level == 'native'")
    native = native.set_index("cell_id")
    if not native.index.is_unique:
        raise ValueError("Duplicate frozen native match for a physical cell")
    native = native.loc[cells.index]
    np.testing.assert_array_equal(cells.known_change, native.published_mismatch)
    if not (native.reference_id == model["reference_id"]).all():
        raise ValueError(
            "Frozen ChipSuite and local scores must share the UO reference"
        )
    native_thresholds = json.loads((UO / "repair_method.json").read_text())
    cells["native_frozen"] = np.maximum(
        native.image_error / native_thresholds["image_threshold"],
        native.via_error / native_thresholds["via_threshold"],
    )
    cells["native_alarm"] = native.alarm.astype(bool)
    # Raising the native score's cutoff scales both published component cutoffs together.
    methods = {
        "rms": (model["rms_threshold"], "rms_alarm"),
        "simple_max_px": (limits["simple_max_px"], "simple_alarm"),
        "position_score": (limits["position_score"], "element_alarm"),
        "native_frozen": (1.0, "native_alarm"),
    }
    return cells, methods


def evaluate(cells, method, threshold, alarm):
    y = cells.known_change.astype(bool).to_numpy()
    s = cells[method].to_numpy(dtype=float)
    if not np.isfinite(s).all() or int(y.sum()) != 1:
        raise ValueError("Finite scores and one confirmed positive are required")
    pred = s > threshold
    np.testing.assert_array_equal(pred, cells[alarm].astype(bool))
    n = int((~y).sum())
    fp, tp = int(pred[~y].sum()), int(pred[y].sum())
    op = dict(
        tp=tp,
        fp=fp,
        tn=n - fp,
        fn=1 - tp,
        fpr=fp / n,
        recall=tp,
        precision=tp / (tp + fp) if tp + fp else np.nan,
        threshold=threshold,
        comparison=">",
    )
    fpr, tpr, roc_thresh = roc_curve(y, s, drop_intermediate=False)
    prec, recall, pr_thresh = precision_recall_curve(y, s, drop_intermediate=False)
    curves = dict(
        fpr=fpr,
        tpr=tpr,
        roc_thresholds=roc_thresh,
        precision=prec,
        recall=recall,
        pr_thresholds=pr_thresh,
    )
    positive_score = s[y].item()
    above = int((s[~y] > positive_score).sum())
    tied = int((s[~y] == positive_score).sum())
    auc = roc_auc_score(y, s)
    ap = average_precision_score(y, s)
    # With one positive, these closed forms also check tied scores and sweep direction.
    np.testing.assert_allclose(
        [auc, ap], [1 - (above + 0.5 * tied) / n, 1 / (1 + above + tied)], atol=1e-12
    )
    metrics = dict(
        prevalence=1 / len(y),
        roc_auc=auc,
        average_precision=ap,
        positive_rank=1 + above,
        positive_rank_end=1 + above + tied,
        positive_score=positive_score,
        false_alarms_at_positive_score=above + tied,
    )
    return metrics, op, curves


def main():
    cells, methods = read_evaluation()
    metric_records, op_records, diagnostic, curves = [], [], [], {}
    for method, (threshold, alarm) in methods.items():
        scores, op, series = evaluate(cells, method, threshold, alarm)
        row = dict(method=method, positive=1, negative=len(cells) - 1)
        metric_records.append({**row, **scores})
        op_records.append({**row, **op})
        for key, values in series.items():
            curves[f"{method}__{key}"] = values
        old = cells[cells.split.eq("test")]
        scores, op, _ = evaluate(old, method, threshold, alarm)
        diagnostic.append(
            dict(method=method, positive=1, negative=len(old) - 1, **scores, **op)
        )
    OUT.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(metric_records).to_csv(OUT / "contact_metrics.csv", index=False)
    pd.DataFrame(op_records).to_csv(OUT / "contact_operating.csv", index=False)
    pd.DataFrame(diagnostic).to_csv(OUT / "contact_original_test.csv", index=False)
    np.savez_compressed(OUT / "contact_curves.npz", **curves)
    print(pd.DataFrame(metric_records).to_string(index=False))
    print(pd.DataFrame(op_records).to_string(index=False))


if __name__ == "__main__":
    main()
