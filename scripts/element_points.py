"""Export UO/R180 detections for element-level checks using the frozen YOLO checkpoint."""

import argparse
import contextlib
import csv
import gzip
import hashlib
import io
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
import subprocess
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/element_study/points.csv.gz"
PILOT = ROOT / "results/uo_study"
BOX = ("x0", "y0", "x1", "y1")
ARCHIVED = "yolo_centers_at_selected_confidence_xy"
FIELDS = ["cell_id", "tile", "split", "known_change", "points_xy", *BOX]
SIDE = 4096


def read_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def native_boxes():
    """Recover the same native ROI and designated TIFF as the resolution study."""
    from full_chipsuite import geometry, grid, hough_path, inventory, upstream
    from full_chipsuite_score import rois

    wanted = json.load(sys.stdin)
    ids = {int(cid[3:]): cid for cid in wanted}
    result = {}
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        upstream()
        layout, stitching = geometry(), grid()
        plan = inventory(layout, stitching)
        if not all(hough_path(*pos).is_file() for pos in plan):
            raise FileNotFoundError("Run full_chipsuite.py --stage hough first.")
        locations = rois(layout, stitching, plan, partial=True)
        for pos, items in locations.items():
            tile = plan[pos][0]
            if tile not in wanted.values():
                continue
            for i, *box in items.get("std", ()):
                cid = ids.get(int(i))
                if cid is not None and wanted[cid] == tile:
                    result[cid] = list(map(int, box))
    if result.keys() != wanted.keys():
        raise ValueError("Missing or unexpected native ROI.")
    print(json.dumps(result))


def construct_rows(native_python):
    all_pilot = read_rows(PILOT / "yolo_manifest.csv")
    pilot = [r for r in all_pilot if (r["type"], r["orientation"]) == ("UO", "R180")]
    protected = {r["tile"] for r in all_pilot if r["split"] in ("train", "val")}
    tile_xy = {
        r["tile"]: (int(r["px"]), int(r["py"]))
        for r in read_rows(ROOT / "data/full_chip/tiles.csv")
    }
    protected_origins = np.array([tile_xy[name] for name in protected])

    def overlaps_protected(tile):
        delta = np.abs(np.asarray(tile_xy[tile]) - protected_origins)
        return bool(np.any((delta < SIDE).all(axis=1)))

    assert not any(overlaps_protected(r["tile"]) for r in pilot if r["split"] == "test")
    nominal = {
        r["cell_id"]
        for r in read_rows(PILOT / "resolution_per_cell.csv")
        if r["published_mismatch"] == "0"
        and r["template_policy"] == "frozen"
        and r["level"] == "native"
    }
    with np.load(ROOT / "results/full_chip/baseline_flags.npz") as archive:
        observed, names = archive["observed_tile"], archive["tile_names"]
    tiled = {cid: str(names[observed[int(cid[3:])]]) for cid in nominal}
    seen = {r["cell_id"] for r in pilot}
    extra = {
        cid: tile
        for cid, tile in tiled.items()
        if cid not in seen and not overlaps_protected(tile)
    }
    command = (
        [native_python]
        if native_python
        else [
            "uv",
            "run",
            "--no-project",
            "--python",
            "3.10",
            "--with",
            "numpy==1.23.0",
            "--with",
            "gdspy==1.6.11",
            "--with",
            "imutils==0.5.4",
            "--with",
            "opencv-python-headless==4.6.0.66",
            "python",
        ]
    )
    raw = subprocess.run(
        [*command, __file__, "--native-boxes"],
        input=json.dumps(extra),
        text=True,
        capture_output=True,
    )
    if raw.returncode:
        raise RuntimeError(raw.stderr)
    boxes = json.loads(raw.stdout)
    rows = [
        dict(
            cell_id=r["cell_id"],
            tile=r["tile"],
            split=r["split"],
            known_change=int(r["known_change"]),
            points_xy=r[ARCHIVED],
            **{k: int(r[k]) for k in BOX},
        )
        for r in pilot
    ]
    for cid, tile in sorted(extra.items()):
        rows.append(
            dict(
                cell_id=cid,
                tile=tile,
                split="extra",
                known_change=0,
                points_xy="",
                **dict(zip(BOX, boxes[cid])),
            )
        )
    return rows


def fill_predictions(rows, device):
    import torch
    from ultralytics import YOLO
    from uo_yolo_pilot import MODEL, REFERENCE, SEED, predict_centers

    summary = json.loads((PILOT / "yolo_summary.json").read_text())
    if (
        hashlib.sha256(MODEL.read_bytes()).hexdigest()
        != summary["config"]["model_sha256"]
    ):
        raise ValueError("Unexpected YOLO checkpoint.")
    confidence = summary["confidence"]
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    detector = YOLO(str(MODEL))
    fresh = defaultdict(list)
    for r in rows:
        # Keep the original held-out results; reproduce a saved train reference as a cross-check.
        if r["split"] in ("train", "extra"):
            fresh[r["tile"]].append(r)
    for tile, group in sorted(fresh.items()):
        gray = cv2.imread(str(ROOT / "data/raw/tiles" / tile), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise OSError(tile)
        for start in range(0, len(group), 8):
            batch = group[start : start + 8]
            images = [
                cv2.cvtColor(
                    gray[r["y0"] : r["y1"], r["x0"] : r["x1"]], cv2.COLOR_GRAY2BGR
                )
                for r in batch
            ]
            for r, image, (xy, conf) in zip(
                batch, images, predict_centers(detector, images, device)
            ):
                # Ultralytics can skip later batch entries when its wall-clock NMS
                # budget expires on a busy GPU. A single-image pass cannot skip a peer.
                if not len(xy):
                    xy, conf = predict_centers(detector, [image], device)[0]
                pts = np.round(xy[conf >= confidence].astype(float), 2)
                if r["cell_id"] == f"90-{REFERENCE:06}":
                    expected = np.asarray(json.loads(r["points_xy"]))
                    np.testing.assert_allclose(pts, expected, rtol=0, atol=0.011)
                    continue
                r["points_xy"] = json.dumps(pts.tolist())
    for r in rows:
        pts = np.asarray(json.loads(r["points_xy"]), dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 2 or not np.isfinite(pts).all():
            raise ValueError(f"Invalid point data for {r['cell_id']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-boxes", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--native-python",
        help="Python with the pinned ChipSuite dependencies. Otherwise use uv.",
    )
    parser.add_argument("--device", default="mps", choices=["cpu", "mps"])
    args = parser.parse_args()
    if args.native_boxes:
        native_boxes()
        return
    rows = construct_rows(args.native_python)
    fill_predictions(rows, args.device)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    temp = OUT.with_suffix(".partial")
    with (
        temp.open("wb") as stream,
        gzip.GzipFile(filename="", fileobj=stream, mode="wb", mtime=0) as zipped,
    ):
        with io.TextIOWrapper(zipped, encoding="utf-8", newline="") as text:
            writer = csv.DictWriter(text, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda r: r["cell_id"]))
    temp.replace(OUT)
    print(Counter(r["split"] for r in rows))


if __name__ == "__main__":
    main()
