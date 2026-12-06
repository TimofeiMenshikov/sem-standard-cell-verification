"""Evaluate the frozen expanded type classifier with each native framing policy."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from methods_neural import load_predict_neural  # noqa: E402

OUT = ROOT / "results/frame_study"
MODEL = ROOT / "models/pair_study/classifier"
ARMS = {"project_gds": "", "catboost": "pred_", "chipsuite": "target_"}
SIDES = ("x0", "y0", "x1", "y1")


def canonical_crop(gray, box, orientation):
    x0, y0, x1, y1 = box
    h, w = gray.shape
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f"Outside the designated tile: {box}")
    patch = gray[y0:y1, x0:x1].T
    if orientation in ("R180", "MY"):
        patch = patch[::-1, ::-1]
    if orientation in ("MX", "MY"):
        patch = patch[::-1, :]
    return cv2.resize(patch, (64, 32), interpolation=cv2.INTER_AREA)


def main():
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    frames = pd.read_csv(OUT / "frame_predictions.csv.gz", keep_default_na=False)
    rows = frames.loc[frames.split.eq("test")].copy()
    names = pd.Index(json.loads((MODEL / "classes.json").read_text()))
    if len(names) != 116 or not names.is_unique:
        raise ValueError("Unexpected frozen classifier vocabulary")
    total = len(rows)
    rows = rows[rows.cell_type.isin(names)].reset_index(drop=True)
    ids = rows.row_id.to_numpy()
    expected = names.get_indexer(rows.cell_type)
    positive = rows.known_change.to_numpy(dtype=bool)
    case = np.flatnonzero(rows.cell_id.eq("90-330522")).item()
    assert positive.sum() == 6 and rows.row_id.is_unique
    assert set(rows.orientation).issubset({"R0", "R180", "MX", "MY"})
    assert np.array_equal(
        rows.cell_id.to_numpy(), np.array([f"90-{i:06d}" for i in ids])
    )
    crops = {name: np.empty((len(rows), 32, 64), np.uint8) for name in ARMS}
    boxes = {
        name: rows[[prefix + s for s in SIDES]].to_numpy(dtype=int)
        for name, prefix in ARMS.items()
    }
    orient = rows.orientation.to_numpy()
    for tile, ix in rows.groupby("tile").indices.items():
        gray = cv2.imread(str(ROOT / "data/raw/tiles" / tile), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise OSError(tile)
        for i in ix:
            for name in ARMS:
                crops[name][i] = canonical_crop(gray, boxes[name][i], orient[i])
    stored = np.load(ROOT / "data/full_chip/images.npy", mmap_mode="r")
    np.testing.assert_array_equal(crops["project_gds"], stored[ids])
    with np.load(
        ROOT / "results/full_chip/neural_scores.npz", allow_pickle=False
    ) as ds:
        archived = ds["expanded_cnn"][ids]
        archived_type = ds["expanded_cnn_label"][ids]
    cfg = json.loads((ROOT / "results/full_chip/neural_methods.json").read_text())
    assert "expanded_cnn" not in cfg["strict_greater"]
    threshold = cfg["thresholds"]["expanded_cnn"]
    summary, cases = [], []
    for name in ARMS:
        logp = load_predict_neural(MODEL, crops[name], "cell_cnn")["cell_cnn"]
        risk = -logp[np.arange(len(rows)), expected]
        argmax = logp.argmax(axis=1)
        alarm = risk >= threshold
        if name == "project_gds":
            np.testing.assert_allclose(risk, archived, atol=2e-5, rtol=2e-5)
            np.testing.assert_array_equal(argmax, archived_type)
            np.testing.assert_array_equal(alarm, archived >= threshold)
        summary.append(
            dict(
                framing=name,
                all_test_frames=total,
                unsupported_types_instances=total - len(rows),
                ordinary=int((~positive).sum()),
                known_changes=int(positive.sum()),
                found=int((alarm & positive).sum()),
                false_alarms=int((alarm & ~positive).sum()),
                nominal_type_accuracy=float(
                    (argmax[~positive] == expected[~positive]).mean()
                ),
                uo_alarm=int(alarm[case]),
                uo_predicted_type=names[argmax[case]],
                uo_expected_probability=float(np.exp(-risk[case])),
                fixed_risk_threshold=threshold,
            )
        )
        for i in np.flatnonzero(positive):
            cases.append(
                dict(
                    framing=name,
                    cell_id=rows.cell_id.iat[i],
                    expected_type=names[expected[i]],
                    predicted_type=names[argmax[i]],
                    expected_probability=float(np.exp(-risk[i])),
                    risk=float(risk[i]),
                    alarm=int(alarm[i]),
                )
            )
    pd.DataFrame(summary).to_csv(OUT / "frame_cnn.csv", index=False)
    pd.DataFrame(cases).to_csv(OUT / "frame_cnn_cases.csv", index=False)
    print(pd.DataFrame(summary).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
