"""ROC and precision–recall of frozen detectors on the common physical full-chip test.

full_curves.npz stores sklearn arrays by method, with suffixes __fpr, __tpr,
__roc_thresholds, __precision, __recall, __pr_thresholds. Recall is descending
in the PR arrays. The precision=1 endpoint at recall=0 has no threshold.
full_metrics.csv uses non-interpolated average precision. full_operating.csv
also includes the two binary-only baselines, with no ranking or AUC assigned.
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

from full_chip_compare import COMMON_FUNCTION, load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/curve_study"
FULL = ROOT / "results/full_chip"
UO = ROOT / "results/uo_study"
CONTINUOUS = (
    "expanded_cnn",
    "expanded_pair_multi",
    "expanded_combined",
    "template_zncc",
    "template_sqdiff_shift",
)


def operating(method, target, flag, threshold):
    tp = np.count_nonzero(flag & target)
    fp = np.count_nonzero(flag & ~target)
    p = int(target.sum())
    n = len(target) - p
    return dict(
        method=method,
        positive=p,
        negative=n,
        tp=tp,
        fp=fp,
        tn=n - fp,
        fn=p - tp,
        fpr=fp / n,
        recall=tp / p,
        precision=tp / (tp + fp) if tp + fp else np.nan,
        threshold=threshold,
    )


def combined_flag(rows, shared, alarms):
    archived = pd.read_csv(UO / "repair_alerts.csv")
    ids = archived.cell_id.str[3:].to_numpy(dtype=int)
    np.testing.assert_array_equal(
        rows.cell_id.iloc[ids].to_numpy(), archived.cell_id.to_numpy()
    )
    np.testing.assert_array_equal(shared[ids], archived.in_previous_common.eq(1))
    candidates = np.flatnonzero(
        shared & (alarms["native_frozen"] | alarms["expanded_combined"])
    )
    np.testing.assert_array_equal(np.sort(ids[shared[ids]]), candidates)
    flag = np.zeros(len(rows), dtype=bool)
    flag[ids] = archived.hybrid_flag.to_numpy(dtype=bool)
    return flag[shared]


def main():
    rows, filler, truth, scores, alarms = load()
    valid = np.logical_and.reduce([np.isfinite(scores[m]) for m in COMMON_FUNCTION])
    shared = rows.fresh.eq(1).to_numpy() & ~filler & valid
    target = truth[shared]
    p, n = int(target.sum()), int((~target).sum())
    if (p, n) != (6, 160354):
        raise ValueError(f"Unexpected common functional test counts: {(p, n)}")
    config = json.loads((FULL / "neural_methods.json").read_text())
    thresholds = config["thresholds"].copy()
    thresholds.update(
        pd.read_csv(ROOT / "results/comparison.csv").set_index("method").threshold_val
    )
    previous = (
        pd.read_csv(FULL / "comparison.csv")
        .query("task=='functional' and area=='fresh' and support=='common'")
        .set_index("method")
    )
    metrics, decisions, ranks, arrays = [], [], [], {}
    positive_ids = rows.loc[shared & truth, "cell_id"].to_numpy()
    for method in CONTINUOUS:
        risk = scores[method][shared]
        flag = alarms[method][shared]
        np.testing.assert_array_equal(risk >= thresholds[method], flag)
        decisions.append(operating(method, target, flag, thresholds[method]))
        for cell_id, score in zip(positive_ids, risk[target]):
            ranks.append(
                dict(
                    method=method,
                    cell_id=cell_id,
                    score=float(score),
                    rank_first=1 + int((risk > score).sum()),
                    rank_last=int((risk >= score).sum()),
                )
            )
        fpr, tpr, roc_cut = roc_curve(target, risk, drop_intermediate=False)
        precision, recall, pr_cut = precision_recall_curve(
            target, risk, drop_intermediate=False
        )
        for key, arr in dict(
            fpr=fpr,
            tpr=tpr,
            roc_thresholds=roc_cut,
            precision=precision,
            recall=recall,
            pr_thresholds=pr_cut,
        ).items():
            arrays[f"{method}__{key}"] = arr

        # Cross-check ties explicitly. Tied positives enter the ranking in one group.
        positive_scores, counts = np.unique(risk[target], return_counts=True)
        concordance = 0.0
        ap = 0.0
        for score, count in zip(positive_scores, counts):
            nominal = risk[~target]
            concordance += count * (
                (nominal < score).sum() + 0.5 * (nominal == score).sum()
            )
            ap += count * (risk[target] >= score).sum() / (risk >= score).sum()
        auc = roc_auc_score(target, risk)
        average_prec = average_precision_score(target, risk)
        np.testing.assert_allclose(
            [auc, average_prec], [concordance / (p * n), ap / p], atol=1e-12
        )
        metrics.append(
            dict(
                method=method,
                positive=p,
                negative=n,
                prevalence=p / (p + n),
                roc_auc=auc,
                average_precision=average_prec,
            )
        )
    decisions.append(
        operating("native_frozen", target, alarms["native_frozen"][shared], np.nan)
    )
    for d in decisions:
        reference = previous.loc[d["method"]]
        if (d["tp"], d["fp"]) != (reference.tp, reference.fp):
            raise ValueError(f"Working point mismatch for {d['method']}")

    hybrid = operating("hybrid", target, combined_flag(rows, shared, alarms), np.nan)
    expected = (
        pd.read_csv(UO / "repair_results.csv")
        .query(
            "scope=='fresh_previous_common' and method=='primary_via_or_neural_confirmed_image'"
        )
        .iloc[0]
    )
    assert (hybrid["tp"], hybrid["fp"]) == (expected.tp, expected.fp)
    decisions.append(hybrid)
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "full_curves.npz", **arrays)
    pd.DataFrame(metrics).to_csv(OUT / "full_metrics.csv", index=False)
    pd.DataFrame(decisions).to_csv(OUT / "full_operating.csv", index=False)
    pd.DataFrame(ranks).to_csv(OUT / "full_positive_ranks.csv", index=False)
    print(pd.DataFrame(metrics).to_string(index=False))
    print(pd.DataFrame(decisions).to_string(index=False))


if __name__ == "__main__":
    main()
