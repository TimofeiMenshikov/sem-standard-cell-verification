"""Combine the resolution ablation and the repaired detector on the same held-out positions."""

import json
from pathlib import Path
import numpy as np
import pandas as pd

from full_chip_compare import COMMON_FUNCTION, load

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/uo_study"
TARGET = 330522


def main():
    rows, filler, truth, scores, alarms = load()
    shared = (
        rows.fresh.eq(1).to_numpy()
        & ~filler
        & np.logical_and.reduce([np.isfinite(scores[k]) for k in COMMON_FUNCTION])
    )
    assert np.sum(shared & truth) == 6 and (shared & ~truth).sum() == 160354
    assert not (shared & rows.mosaic_crop.eq(1).to_numpy()).any()
    kept = {
        k: alarms[k]
        for k in [
            "original_cnn",
            "expanded_cnn",
            "expanded_combined",
            "native_frozen",
            "native_online",
        ]
    }
    for arm in ("upsampled_control", "native_detail"):
        with np.load(OUT / f"cnn_{arm}.npz") as ds:
            risk = np.full(len(rows), np.nan)
            risk[ds["row_id"]] = ds["risk"]
        assert np.isfinite(risk[shared]).all()
        cfg = json.loads((OUT / f"cnn_{arm}.json").read_text())
        kept[arm] = risk >= cfg["threshold"]
        assert cfg["case_alarm"] == bool(kept[arm][TARGET])
    alerts = pd.read_csv(OUT / "repair_alerts.csv")
    ids = alerts.cell_id.str[3:].to_numpy(dtype=int)
    np.testing.assert_array_equal(shared[ids], alerts.in_previous_common.eq(1))
    candidates = np.sort(
        np.flatnonzero(shared & (alarms["native_frozen"] | alarms["expanded_combined"]))
    )
    np.testing.assert_array_equal(np.sort(ids[shared[ids]]), candidates)
    kept["hybrid_via_or_neural_confirmed_image"] = np.zeros(len(rows), bool)
    kept["hybrid_via_or_neural_confirmed_image"][ids] = alerts.hybrid_flag.to_numpy(
        dtype=bool
    )
    records = []
    for arm, flag in kept.items():
        records.append(
            dict(
                method=arm,
                known=int(sum(shared & truth)),
                ordinary=int(sum(shared & ~truth)),
                found=int(sum(shared & truth & flag)),
                false_alarms=int(sum(shared & ~truth & flag)),
                uo_alarm=int(flag[TARGET]),
            )
        )
    df = pd.DataFrame(records)
    repair = (
        pd.read_csv(OUT / "repair_results.csv")
        .query(
            "scope=='fresh_previous_common' and method=='primary_via_or_neural_confirmed_image'"
        )
        .iloc[0]
    )
    assert (df.iloc[-1].found, df.iloc[-1].false_alarms) == (repair.tp, repair.fp)
    df.to_csv(OUT / "comparison.csv", index=False)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
