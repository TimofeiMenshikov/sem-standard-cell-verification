"""Reproduce the decisions and compare the published missed case with ordinary UO cells."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from full_chip_compare import COMMON_FUNCTION, load
from methods_neural import load_predict_neural
from pair_verifier import load_verifier


CASE = "90-330522"
OUT = ROOT / "results/uo_study"


def main():
    torch.set_num_threads(2)
    rows, is_filler, known_change, risk, flags = load()
    idx, = np.flatnonzero(rows.cell_id.eq(CASE))
    expected = rows.cell_type.iat[idx]
    assert expected == "UO" and known_change[idx] and not is_filler[idx]
    assert rows.row_id.iat[idx] == idx and rows.fresh.iat[idx] == 1
    settings = json.loads((ROOT / "results/full_chip/neural_methods.json").read_text())
    images = np.load(ROOT / "data/full_chip/images.npy", mmap_mode="r")
    crop = images[idx:idx + 1]
    fresh_functional = ~is_filler & rows.fresh.eq(1).to_numpy()
    nominal_same = fresh_functional & ~known_change & rows.cell_type.eq(expected).to_numpy()
    common = fresh_functional & np.logical_and.reduce([np.isfinite(risk[m]) for m in COMMON_FUNCTION])
    summary = {
        "cell_id": CASE, "expected_type": expected,
        "actual_physical_type_in_project_ground_truth": None,
        "crop_shape": list(crop.shape[1:]),
        "fresh_ordinary_UO": int(nominal_same.sum()),
        "common_fresh_functional_nominal": int(np.count_nonzero(common & ~known_change)),
        "common_fresh_functional_known_changes": int(np.count_nonzero(common & known_change)),
        "classification": {}, "reference_comparison": {}, "detection": {},
    }
    ref_rows = []
    with np.load(ROOT / "results/full_chip/neural_scores.npz", allow_pickle=False) as scored:
        for name, folder, network in [
            ("original_mlp", "models", "pixel_mlp"), ("original_cnn", "models", "cell_cnn"),
            ("expanded_cnn", "models/pair_study/classifier", "cell_cnn"),
        ]:
            vocab = settings["argmax_columns"][name + "_label"]
            names = np.array(settings["classes"][vocab])
            logp = load_predict_neural(ROOT / folder, crop, network)[network][0]
            expected_pos, = np.flatnonzero(names == expected)
            np.testing.assert_allclose(-logp[expected_pos], risk[name][idx], atol=2e-5)
            prediction = names[scored[name + "_label"]]
            assert names[logp.argmax()] == prediction[idx]
            mismatch = prediction != rows.cell_type.to_numpy()
            threshold = settings["thresholds"][name]
            summary["classification"][name] = {
                "top_three_softmax": {names[j]: float(np.exp(logp[j])) for j in np.argsort(-logp)[:3]},
                "expected_probability": float(np.exp(logp[expected_pos])),
                "alarm_if_expected_probability_at_most": float(np.exp(-threshold)),
                "ordinary_UO_with_argmax_other_type": int(np.sum(mismatch & nominal_same)),
                "alternative_argmax_rule_on_common_fresh": {
                    "case_alarm": bool(mismatch[idx]), "fp": int(np.sum(common & ~known_change & mismatch)),
                    "tp": int(np.sum(common & known_change & mismatch)),
                },
            }
    with torch.inference_mode():
        for variant in ["original", "expanded"]:
            verifier = load_verifier(ROOT / "models/pair_study" / ("pair_" + variant))
            query = verifier.encode(crop)
            ids = verifier.indices[expected]
            values = verifier.net.compare(query, verifier.bank[ids]).numpy()
            method = variant + "_pair_multi"
            np.testing.assert_allclose(np.median(values), risk[method][idx], atol=2e-5)
            refs = verifier.templates.iloc[ids][["cell_id", "tile", "ref_rank"]].copy()
            refs.insert(0, "method", method)
            refs["case_to_reference_mismatch_logit"] = values
            ref_rows.append(refs)
            summary["reference_comparison"][method] = {
                "count": len(ids), "min": float(values.min()), "median": float(np.median(values)),
                "max": float(values.max()), "threshold_on_median": settings["thresholds"][method],
            }
    for name in ["original_mlp", "original_cnn", "expanded_cnn", "original_pair_multi",
                 "expanded_pair_multi", "expanded_combined"]:
        values = risk[name]
        score = values[idx]
        valid = np.isfinite(values) & ~is_filler
        summary["detection"][name] = {
            "case_risk": float(score), "threshold": settings["thresholds"][name],
            "case_alarm": bool(flags[name][idx]), "all_functional_scored": int(valid.sum()),
            "rank_all_functional_min": 1 + int(np.sum(valid & (values > score))),
            "rank_all_functional_max": int(np.sum(valid & (values >= score))),
            "fresh_ordinary_UO_with_risk_at_least_case": int(np.sum(nominal_same & (values >= score))),
            "fresh_ordinary_UO_working_threshold_fp": int(np.sum(nominal_same & flags[name])),
            "fp_if_cut_at_case_on_common_fresh": int(np.sum(common & ~known_change & (values >= score))),
        }
    OUT.mkdir(parents=True, exist_ok=True)
    pd.concat(ref_rows, ignore_index=True).to_csv(OUT / "score_references.csv", index=False)
    (OUT / "score_diagnosis.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
