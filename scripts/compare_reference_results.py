"""Align saved decisions of the native ChipSuite baseline and the learned detectors by GDS ID."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results"


def metrics(rows, risk, threshold, strict=False):
    pos = rows.is_known_functional_change.eq(1).to_numpy()
    flag = (risk > threshold if strict else risk >= threshold).to_numpy()
    return {"positives": int(pos.sum()), "negatives": int((~pos).sum()),
            "tp": int((pos & flag).sum()), "fp": int((~pos & flag).sum())}


def main():
    summary = json.loads((OUT/"summary.json").read_text())
    standard = pd.read_csv(OUT/"comparison.csv").set_index("method")
    native_summary = json.loads((OUT/"chipsuite_native.json").read_text())
    source = pd.read_csv(OUT/"chipsuite_physical.csv").set_index("cell_id")
    models = pd.read_csv(OUT/"confirmed_scores.csv").set_index("cell_id")
    if set(source.index) != set(models.index):
        raise ValueError("Functional cases differ between the native and learned evaluation.")
    eligible = source.status.eq("scored") & models[summary["selected"]].notna()
    shared = models.loc[eligible]
    reference = source.loc[shared.index]
    if not np.array_equal(reference.is_known_functional_change, shared.is_known_functional_change):
        raise ValueError("Labels differ for shared cells.")
    defs = [("ChipSuite_published", reference.risk_nominal, 1, True),
            ("ChipSuite_val90", reference.risk_nominal, native_summary["val_threshold"], False)]
    for name in standard.index:
        defs.append((name, shared[name], standard.loc[name].threshold_val, False))
    by_method = []
    pos = shared.is_known_functional_change.eq(1)
    for name, risk, threshold, strict in defs:
        if not np.isfinite(risk).all():
            raise ValueError("Scores missing on the intersection.")
        matched = float(risk[pos].min())  # descriptive comparison at 6/6 detection
        by_method.append({"method":name, **metrics(shared,risk,threshold,strict),
                          "fp_at_all_positives": metrics(shared,risk,matched)["fp"]})
    pd.DataFrame(by_method).to_csv(OUT/"confirmed_common.csv",index=False)

    # Reuse the exact counterfactual reference already assigned by the common experiment.
    native_test = pd.read_csv(OUT/"chipsuite_native.csv").query('split == "test"')
    pairs = pd.read_csv(OUT/"paired_test.csv").merge(
        native_test[["cell_id","counterfactual_type","risk_nominal","risk_counterfactual"]],
        on=["cell_id","counterfactual_type"], validate="one_to_one")
    if len(pairs) != len(native_test):
        raise ValueError("The learned and native methods must score the same image/reference pairs.")
    counter_results = []
    def add(name,n,p,th,strict=False):
        fp = int(((n > th) if strict else (n >= th)).sum())
        tp = int(((p > th) if strict else (p >= th)).sum())
        counter_results.append(dict(method=name,n_pairs=len(n),fp=fp,tp=tp,fpr=fp/len(n),recall=tp/len(p)))
    add("ChipSuite_published",pairs.risk_nominal,pairs.risk_counterfactual,1,True)
    add("ChipSuite_val90",pairs.risk_nominal,pairs.risk_counterfactual,native_summary["val_threshold"])
    for k in standard.index:
        add(k,pairs[k+"_original"],pairs[k+"_counterfactual"],standard.loc[k].threshold_val)
    pd.DataFrame(counter_results).to_csv(OUT/"paired_common.csv",index=False)


if __name__ == "__main__":
    main()
