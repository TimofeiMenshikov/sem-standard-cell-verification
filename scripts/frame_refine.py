# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["catboost==1.2.10", "numpy==2.5.5", "pandas==3.1.2", "opencv-python-headless==5.1.0.95"]
# ///
"""Refine a project bounding box using native SEM column profiles and CatBoost."""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor, __version__ as catboost_version

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/frame_study"
MODELS = ROOT / "models/frame_study"
CACHE = ROOT / "tmp/frame_study"
BOX = ["x0", "y0", "x1", "y1"]
TARGET = ["target_" + name for name in BOX]
RADIUS = 48
BAND = 64
VARIANTS = ("gds", "median", "brightness", "catboost")
FEATURE_VERSION = 1


def open_gray(path):
    frame = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if frame is None:
        raise OSError(f"Could not read grayscale SEM image {path}")
    return frame


def column_bands(image):
    # Keep one of every eight scanlines. The prefix sum allows height ranges to be reused.
    sections = []
    for y in range(0, image.shape[0], BAND):
        sample = image[y : y + BAND : 8].astype("float32")
        sections.append(sample.mean(axis=0))
    bands = np.stack(sections)
    return np.vstack([np.zeros_like(bands[0]), np.cumsum(bands, axis=0)])


def box_features(prefix, shape, box):
    h, w = shape
    x0, y0, x1, y1 = map(int, box)
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError(f"Bounding box {box} extends beyond the TIFF {shape}.")
    width, height = x1 - x0, y1 - y0
    values = [width, height, x0 / w, y0 / h, x1 / w, y1 / h]
    peaks = []
    columns = np.clip(
        np.array([x0, x1])[:, None] + np.arange(-RADIUS, RADIUS + 1), 0, w - 1
    )
    for begin, end in [(0, h), (y0 - 480, y1 + 480), (y0, y1)]:
        lo = max(0, begin // BAND)
        hi = min(len(prefix) - 1, (end + BAND - 1) // BAND)
        cut = (prefix[hi, columns] - prefix[lo, columns]) / (hi - lo)
        for profile in cut:
            smooth = np.convolve(
                np.pad(profile, 2, mode="edge"), [0.1, 0.2, 0.4, 0.2, 0.1], mode="valid"
            )
            idx = smooth.argmax()
            peaks.append(idx - RADIUS)
            gradient = np.gradient(smooth)
            median = np.median(smooth)
            high = np.maximum(0, smooth - (median + 0.5 * (smooth[idx] - median)))
            centroid = np.dot(high, np.arange(-RADIUS, RADIUS + 1)) / max(
                high.sum(), 1e-5
            )
            values.extend(
                [
                    idx - RADIUS,
                    centroid,
                    gradient.argmax() - RADIUS,
                    gradient.argmin() - RADIUS,
                    median,
                    smooth[idx] - median,
                    gradient.max(),
                    gradient.min(),
                ]
            )
            values.extend((smooth[::8] - median) / max(smooth.std(), 1))
    # Positions of the two brightest near-edge columns measured over the full tile.
    return np.array(values, dtype="float32"), np.array(peaks[:2], dtype="float32")


def features(frame, boxes):
    prefix = column_bands(frame)
    rows = [box_features(prefix, frame.shape, bb) for bb in boxes]
    return np.stack([r[0] for r in rows]), np.stack([r[1] for r in rows])


def extract_table(rows, tile_root, cache, source_hash, workers):
    if cache.exists():
        with np.load(cache, allow_pickle=False) as ds:
            if (
                ds["table_hash"].item() == source_hash
                and ds["version"].item() == FEATURE_VERSION
            ):
                return ds["features"], ds["peaks"], ds["shapes"]
    boxes = rows[BOX].to_numpy(dtype=int)

    def one_tile(group):
        name, ix = group
        im = open_gray(tile_root / name)
        x, p = features(im, boxes[ix])
        return ix, x, p, im.shape

    matrices = None
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for ix, x, p, shape in pool.map(one_tile, rows.groupby("tile").indices.items()):
            if matrices is None:
                matrices = (
                    np.empty((len(rows), x.shape[1]), "float32"),
                    np.empty((len(rows), 2), "float32"),
                    np.empty((len(rows), 2), "int32"),
                )
            matrices[0][ix], matrices[1][ix], matrices[2][ix] = x, p, shape
    x, p, s = matrices
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache,
        table_hash=source_hash,
        version=FEATURE_VERSION,
        features=x,
        peaks=p,
        shapes=s,
    )
    return x, p, s


def clip_box(boxes, shapes):
    b = np.rint(boxes).astype(int)
    height, width = shapes.T
    b[:, 0] = np.clip(b[:, 0], 0, width - 1)
    b[:, 1] = np.clip(b[:, 1], 0, height - 1)
    b[:, 2] = np.clip(b[:, 2], b[:, 0] + 1, width)
    b[:, 3] = np.clip(b[:, 3], b[:, 1] + 1, height)
    return b


def measures(pred, truth):
    err = np.abs(pred - truth)
    wh = np.maximum(
        0, np.minimum(pred[:, 2:], truth[:, 2:]) - np.maximum(pred[:, :2], truth[:, :2])
    )
    overlap = wh.prod(axis=1)
    union = (
        np.prod(pred[:, 2:] - pred[:, :2], axis=1)
        + np.prod(truth[:, 2:] - truth[:, :2], axis=1)
        - overlap
    )
    return err, overlap / union


def experiment(args):
    manifest = OUT / "frame_manifest.csv.gz"
    rows = pd.read_csv(manifest)
    folds = rows.split.to_numpy()
    train, val = folds == "train", folds == "val"
    assert len(set(rows.loc[train, "tile"]) & set(rows.loc[~train, "tile"])) == 0
    assert rows.loc[folds != "test", "known_change"].sum() == 0
    raw, target = rows[BOX].to_numpy(), rows[TARGET].to_numpy()
    tile_root = ROOT / "data/raw/tiles"
    x, p, s = extract_table(
        rows,
        tile_root,
        CACHE / "frame_features.npz",
        hashlib.sha256(manifest.read_bytes()).hexdigest(),
        args.workers,
    )
    print(
        f"Extracted {x.shape[1]} image/geometry features for {len(rows):,} boxes.",
        flush=True,
    )
    delta = target - raw
    peak_delta = np.zeros_like(delta)
    peak_delta[:, [0, 2]] = p
    pred = {
        "gds": raw,
        "median": clip_box(raw + np.median(delta[train], axis=0), s),
        "brightness": clip_box(
            raw + peak_delta + np.median((delta - peak_delta)[train], axis=0), s
        ),
    }
    reg = CatBoostRegressor(
        loss_function="MultiRMSE",
        # The top offset in this 90 nm target is exactly -30 on training fields.
        allow_const_label=True,
        iterations=360,
        depth=6,
        learning_rate=0.07,
        random_seed=42,
        thread_count=args.workers,
        allow_writing_files=False,
        verbose=False,
        od_type="Iter",
        od_wait=40,
    )
    reg.fit(x[train], delta[train], eval_set=(x[val], delta[val]), use_best_model=True)
    MODELS.mkdir(parents=True, exist_ok=True)
    reg.save_model(str(MODELS / "frame.cbm"))
    replica = CatBoostRegressor().load_model(str(MODELS / "frame.cbm"))
    pred["catboost"] = clip_box(raw + replica.predict(x, thread_count=args.workers), s)
    np.testing.assert_array_equal(
        pred["catboost"][:100], clip_box(raw[:100] + reg.predict(x[:100]), s[:100])
    )
    out = rows.copy()
    summary = []
    for name in VARIANTS:
        err, iou = measures(pred[name], target)
        out[name + "_iou"] = iou
        out[name + "_edge_mae"] = err.mean(axis=1)
        if name != "gds":
            for j, coord in enumerate(BOX):
                out[("pred" if name == "catboost" else name) + "_" + coord] = pred[
                    name
                ][:, j]
        for group, mask in (
            ("val", val),
            ("test", folds == "test"),
            ("test_nominal", (folds == "test") & (rows.known_change == 0)),
            ("six_known", rows.known_change == 1),
            ("missed_uo", rows.cell_id.eq("90-330522")),
        ):
            e, q = err[mask], iou[mask]
            summary.append(
                dict(
                    group=group,
                    method=name,
                    n=len(e),
                    mean_iou=q.mean(),
                    median_iou=np.median(q),
                    mean_edge_error_px=e.mean(),
                    horizontal_edge_error_px=e[:, [0, 2]].mean(),
                    vertical_edge_error_px=e[:, [1, 3]].mean(),
                    p95_worst_edge_px=np.quantile(e.max(axis=1), 0.95),
                    within_5px_all_edges=(e.max(axis=1) <= 5).mean(),
                )
            )
    out.to_csv(OUT / "frame_predictions.csv.gz", index=False, float_format="%.8g")
    summ = pd.DataFrame(summary)
    summ.to_csv(OUT / "frame_metrics.csv", index=False, float_format="%.8g")
    meta = dict(
        catboost=catboost_version,
        version=FEATURE_VERSION,
        input_features=x.shape[1],
        iterations_selected=reg.tree_count_,
        labeled_by="Native ChipSuite functional ROI",
        median_train_offsets=np.median(delta[train], axis=0).tolist(),
        brightness_train_offsets=np.median(
            (delta - peak_delta)[train], axis=0
        ).tolist(),
        split_counts=rows.groupby("split").size().to_dict(),
        tile_counts=rows.groupby("split").tile.nunique().to_dict(),
    )
    (OUT / "frame_model.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(summ[summ.group == "test"].to_string(index=False), flush=True)


def inspect(args):
    im = open_gray(args.tiff)
    box = np.array([args.box])
    x, _ = features(im, box)
    reg = CatBoostRegressor().load_model(str(args.model))
    new = clip_box(box + reg.predict(x), np.array([im.shape]))[0]
    a, b, c, d = new
    if args.crop_out:
        args.crop_out.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(args.crop_out), im[b:d, a:c]):
            raise OSError(f"Cannot write {args.crop_out}")
    print(
        json.dumps(
            dict(
                input=box[0].tolist(),
                refined=new.tolist(),
                width=int(c - a),
                height=int(d - b),
            )
        )
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    train = sub.add_parser("train")
    train.add_argument("--workers", type=int, default=4)
    one = sub.add_parser(
        "crop",
        help="Extract a native-resolution SEM crop from a TIFF and approximate GDS box.",
    )
    one.add_argument("--tiff", required=True, type=Path)
    one.add_argument(
        "--box", nargs=4, type=int, required=True, metavar=("X0", "Y0", "X1", "Y1")
    )
    one.add_argument("--crop-out", type=Path)
    one.add_argument("--model", default=MODELS / "frame.cbm", type=Path)
    args = parser.parse_args()
    if args.action == "train":
        experiment(args)
    else:
        inspect(args)
