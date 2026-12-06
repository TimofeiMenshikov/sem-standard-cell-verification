"""Audit saved evaluation cohorts, decisions and inference against the packaged data."""
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from detector import rank_cells, read_cells
from methods_neural import load_predict_neural


def verify_ranking(images, rows, expected, config):
    method = config["method"]
    scores = load_predict_neural(ROOT/"models", images, method)[method]
    actual = rank_cells(rows, scores, config).set_index("cell_id").sort_index()
    expected = expected.set_index("cell_id").sort_index()
    assert expected.index.equals(actual.index)
    for col in ["flag", "rank", "predicted_type", "status"]:
        assert (expected[col].astype("string").fillna("") == actual[col].astype("string").fillna("")).all() or (
            col == "rank" and np.allclose(expected[col].astype(float), actual[col].astype(float), equal_nan=True)
        ), f"Saved and recomputed {col} differ."
    np.testing.assert_allclose(actual.mismatch_score, expected.mismatch_score, atol=1e-5, equal_nan=True)
    unsupported = actual.status.eq("unsupported_type")
    assert actual.loc[unsupported, ["rank","mismatch_score","p_mismatch_scenario","flag"]].isna().all().all()


def main():
    out = ROOT/"results"
    torch.set_num_threads(3)
    config = json.loads((ROOT/"models/detector.json").read_text())
    images, base = read_cells(ROOT/"data")
    external_images, external = read_cells(ROOT/"data", "external_")
    assert set(base.cell_id).isdisjoint(external.cell_id)
    assert base.groupby("tile").split.nunique().max() == 1
    cases = pd.read_csv(ROOT/"data/confirmed_cases.csv")
    assert cases.max_pixel_error.eq(0).all() and len(cases) == 7
    f = external.is_known_functional_change.eq(1)
    assert set(external.loc[f, "cell_id"]) == set(cases.loc[cases.change_kind.eq("functional"), "cell_id"])
    supported = base[base.split.eq("train")].cell_type.value_counts()
    assert set(config["classes"]) == set(supported[supported >= 10].index)
    take = base.split.eq("test")
    verify_ranking(images[take], base[take], pd.read_csv(out/"suspects.csv"), config)
    take = ~external.cell_type.str.contains("FILL_", regex=False)
    verify_ranking(external_images[take], external[take], pd.read_csv(out/"confirmed_ranking.csv"), config)

    pairs = pd.read_csv(out/"paired_test.csv")
    assert not pairs.cell_id.duplicated().any()
    assert set(pairs.cell_id).isdisjoint(cases.cell_id)
    assert set(pairs.cell_id).issubset(base[base.split.eq("test")].cell_id)
    size = base.groupby("cell_type")[["width_um","height_um"]].first()
    assert not pairs.cell_type.eq(pairs.counterfactual_type).any()
    np.testing.assert_array_equal(size.loc[pairs.cell_type].to_numpy(),size.loc[pairs.counterfactual_type].to_numpy())
    for r in pd.read_csv(out/"comparison.csv").itertuples():
        assert r.fp == (pairs[r.method+"_original"] >= r.threshold_val).sum()
        assert r.tp == (pairs[r.method+"_counterfactual"] >= r.threshold_val).sum()
        assert r.n_pairs == len(pairs)
    native = pd.read_csv(out/"chipsuite_physical.csv").set_index("cell_id")
    other = pd.read_csv(out/"confirmed_scores.csv").set_index("cell_id")
    common = other[other[config["method"]].notna() & native.status.eq("scored")]
    truth = common.is_known_functional_change.eq(1)
    table = pd.read_csv(out/"confirmed_common.csv").set_index("method")
    decisions = {config["method"]: common[config["method"]] >= config["threshold"],
                 "ChipSuite_published": native.loc[common.index,"published_alarm"].eq(1)}
    for name, alarms in decisions.items():
        obs = table.loc[name]
        assert (obs.tp,obs.fp,obs.positives,obs.negatives) == (
            (truth & alarms).sum(), (~truth & alarms).sum(), truth.sum(), (~truth).sum()
        )
    filler = pd.read_csv(out/"confirmed_filler.csv")
    assert filler.status.eq("unsupported_type").all() and filler.flag.isna().all()
    binary = pd.read_csv(out/"filler_binary_demo.csv").query('status == "scored"')
    params = json.loads((out/"filler_binary.json").read_text())
    assert len(binary) == params["covered"]
    assert np.array_equal(binary.p_functional > params["threshold"], binary.cnn_flag.astype(bool))
    assert params["nominal_alerts"] == binary.loc[~binary.confirmed_change,"cnn_flag"].sum()
    print("Verified saved neural ranks, threshold decisions, equal-size challenges and confirmed cases.")


if __name__ == "__main__":
    main()
