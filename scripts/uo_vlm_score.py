"""Score the single blinded visual reading after all 24 decisions have been recorded."""

import json
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/uo_study"


def main():
    key = pd.read_csv(OUT / "vlm_key.csv", dtype={"pair": str}).rename(
        columns={"pair": "pair_id", "published_change": "known_change"}
    )
    reader = pd.read_csv(OUT / "vlm_predictions.csv", dtype={"pair_id": str})
    for frame in (key, reader):
        frame["pair_id"] = frame["pair_id"].str.strip().str.zfill(2)
    if len(key) != 24 or set(key.pair_id) != set(reader.pair_id):
        raise ValueError("The key and the reader must cover the same 24 pairs")
    paired = key.merge(reader, on="pair_id", validate="one_to_one").sort_values(
        "pair_id"
    )
    flag = paired.alarm
    confidence = paired.confidence_mismatch
    if not (confidence.between(0, 100).all() and (flag == (confidence >= 50)).all()):
        raise ValueError(
            "Submitted binary decisions must use the prespecified 50 cutoff"
        )
    target = paired.cell_id == "90-330522"
    positive = paired.known_change.eq(1)
    assert positive.sum() == 6 and (target & positive).sum() == 1
    result = {
        "reader": "One fresh Codex multimodal agent in this session, no parent conversation",
        "readers": 1,
        "blind_material": [
            "vlm_blind/set1.png",
            "vlm_blind/set2.png",
            "vlm_blind/set3.png",
            "vlm_blind/set4.png",
        ],
        "decision_instruction": "In each pair the first panel is a measured cell and the second a reference. Decide whether the pair shows a real structural mismatch accounting for overall shift, contrast and ordinary imaging noise. Use your vision directly, no numerical analysis or detection algorithms. Give a forced binary decision for every pair, integer certainty of mismatch 0–100, and succinct observed visual evidence. Use fixed predeclared cutoff >=50 for yes. There is deliberately no given quota of anomalies.",
        "protocol": "24 shuffled, numbered native SEM pairs, no class names, no counts of positives, no masks or distances. Visual inspection only. Forced yes/no at a predeclared cutoff of 50 on a subjective 0–100 mismatch scale.",
        "population": "All six known changes, plus three ordinary cells per change matched on GDS type and orientation. Enriched pilot on a single die.",
        "positive": int(positive.sum()),
        "nominal": int((~positive).sum()),
        "found": int((positive & flag.eq(1)).sum()),
        "false_alarms": int((~positive & flag.eq(1)).sum()),
        "uo_alarm": int(flag[target].item()),
        "uo_certainty_of_mismatch": int(confidence[target].item()),
    }
    ids = paired.cell_id.str[3:].to_numpy(dtype=int)
    full = ROOT / "results/full_chip"
    with np.load(full / "baseline_flags.npz") as ds:
        native = ds["frozen_alarm"][ids]
    with np.load(full / "neural_scores.npz") as ds:
        ensemble = ds["expanded_combined"][ids]
    thresholds = json.loads((full / "neural_methods.json").read_text())["thresholds"]
    if not (np.isfinite(native).all() and np.isfinite(ensemble).all()):
        raise ValueError("Unscored comparison cell")
    decisions = pd.read_csv(OUT / "repair_alerts.csv").set_index("cell_id")
    paired["native_frozen"] = (native == 1).astype(int)
    paired["expanded_combined"] = (ensemble >= thresholds["expanded_combined"]).astype(
        int
    )
    paired["hybrid"] = decisions.hybrid_flag.reindex(
        paired.cell_id, fill_value=0
    ).to_numpy()
    yolo = pd.read_csv(OUT / "yolo_cards.csv").set_index("cell_id")
    if set(yolo.index) != set(paired.cell_id) or not yolo.index.is_unique:
        raise ValueError("YOLO and the visual reader must score the same cards")
    paired["yolo_geometry"] = yolo.flag.loc[paired.cell_id].to_numpy()
    result["same_24_pairs"] = {
        method: {
            "found": int((positive & paired[method].eq(1)).sum()),
            "false_alarms": int((~positive & paired[method].eq(1)).sum()),
            "uo_alarm": int(paired.loc[target, method].item()),
        }
        for method in (
            "alarm",
            "yolo_geometry",
            "native_frozen",
            "expanded_combined",
            "hybrid",
        )
    }
    paired.to_csv(OUT / "vlm_scored.csv", index=False)
    (OUT / "vlm_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
