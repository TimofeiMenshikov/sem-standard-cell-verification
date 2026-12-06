# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = ["numpy==1.23.0", "gdspy==1.6.11", "imutils==0.5.4", "opencv-python-headless==4.6.0.66"]
# ///
"""Test original, median-adjusted, brightness-based, CatBoost and ChipSuite frames on 24 pairs."""

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from full_chipsuite import COMMIT, RAW, ROOT, read_settings, upstream
from full_chipsuite_score import native_algorithm
from uo_resolution import best_error, representation

OUT = ROOT / "results/frame_study"
CARDS = ROOT / "results/uo_study/vlm_key.csv"
COORDINATES = ("x0", "y0", "x1", "y1")


def card_positions(cards):
    """Keep the original designated TIFF and independent ChipSuite box for each position."""
    positions = {}
    for r in cards:
        for id_column, source in [
            ("cell_id", "query"),
            ("frozen_reference_id", "reference"),
        ]:
            key = (r[id_column], r[source + "_tile"])
            box = tuple(map(int, r[source + "_box_xyxy"].split()))
            if positions.setdefault(key, box) != box:
                raise ValueError(f"Inconsistent original card for {key}")
    return positions


def boxes_from_table(path, positions, prefix):
    boxes = {}
    with gzip.open(path, "rt") as source:
        for row in csv.DictReader(source):
            key = (row["cell_id"], row["tile"])
            if key not in positions:
                continue
            if key in boxes:
                raise ValueError(f"Duplicate observation for {key}")
            coords = [float(row[prefix + col]) for col in COORDINATES]
            if not np.all(np.isfinite(coords)):
                raise ValueError(f"Nonfinite coordinates for {key}")
            # Predictions describe pixel edges; slice the TIFF on the nearest pixel edge.
            boxes[key] = tuple(np.rint(coords).astype(int))
    if set(boxes) != set(positions):
        raise ValueError(
            f"Missing boxes for exact cell and TIFF pairs: {set(positions) - set(boxes)}"
        )
    return boxes


def get_patches(boxes, algorithm):
    grouped = defaultdict(list)
    for key, box in boxes.items():
        grouped[key[1]].append((key, box))
    patches = {}
    for tile, items in grouped.items():
        gray = cv2.imread(str(RAW / "tiles" / tile), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise OSError(tile)
        h, w = gray.shape
        for key, (x0, y0, x1, y1) in items:
            if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
                raise ValueError(f"Box outside the common native tile for {key}")
            patches[key] = representation(algorithm, gray[y0:y1, x0:x1].copy())
    return patches


def decisions(cards, method, boxes, algorithm, image_threshold, via_threshold):
    patches = get_patches(boxes, algorithm)
    records = []
    for row in cards:
        qkey = (row["cell_id"], row["query_tile"])
        rkey = (row["frozen_reference_id"], row["reference_tile"])
        query, mask, centers = patches[qkey]
        reference, ref_mask, ref_centers = patches[rkey]
        image_error = best_error(algorithm, query, reference, True)
        via_error = best_error(algorithm, mask, ref_mask, False)
        records.append(
            dict(
                pair_id=row["pair"],
                method=method,
                cell_id=qkey[0],
                reference_id=rkey[0],
                cell_type=row["expected_gds_type"],
                known_change=int(row["published_change"]),
                query_box=" ".join(map(str, boxes[qkey])),
                reference_box=" ".join(map(str, boxes[rkey])),
                query_contacts=len(centers),
                reference_contacts=len(ref_centers),
                image_error=image_error,
                via_error=via_error,
                alarm=int(image_error > image_threshold or via_error > via_threshold),
            )
        )
    return records


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--predictions", type=Path, default=OUT / "frame_predictions.csv.gz")
    p.add_argument("--output", type=Path, default=OUT)
    args = p.parse_args()
    with CARDS.open() as stream:
        cards = list(csv.DictReader(stream))
    if (
        len({r["cell_id"] for r in cards}) != 24
        or sum(int(r["published_change"]) for r in cards) != 6
    ):
        raise ValueError("Unexpected card population")
    positions = card_positions(cards)
    coarse = boxes_from_table(ROOT / "data/full_chip/cells.csv.gz", positions, "")
    if boxes_from_table(args.predictions, positions, "target_") != positions:
        raise ValueError(
            "Training-target protocol differs from the original frozen card boxes"
        )
    if boxes_from_table(args.predictions, positions, "") != coarse:
        raise ValueError("Initial boxes differ from project-native GDS boxes")
    predicted = boxes_from_table(args.predictions, positions, "pred_")
    median = boxes_from_table(args.predictions, positions, "median_")
    brightness = boxes_from_table(args.predictions, positions, "brightness_")
    upstream()
    settings = read_settings()
    alg = native_algorithm("std", settings)
    image_threshold = settings["std"]["set_correlation_value"][0]
    via_threshold = settings["std"]["set_via_correlation_value"][0]
    summary = {}
    records = []
    for method, boxes in [
        ("project_gds", coarse),
        ("train_median", median),
        ("brightness", brightness),
        ("catboost", predicted),
        ("chipsuite", positions),
    ]:
        rows = decisions(cards, method, boxes, alg, image_threshold, via_threshold)
        records.extend(rows)
        positive = [r for r in rows if r["known_change"]]
        nominal = [r for r in rows if not r["known_change"]]
        (case,) = [r for r in rows if r["cell_id"] == "90-330522"]
        summary[method] = dict(
            found=sum(r["alarm"] for r in positive),
            positives=len(positive),
            false_alarms=sum(r["alarm"] for r in nominal),
            ordinary=len(nominal),
            uo_alarm=case["alarm"],
            uo_query_contacts=case["query_contacts"],
            uo_reference_contacts=case["reference_contacts"],
            uo_image_error=case["image_error"],
            uo_via_error=case["via_error"],
        )
    with (ROOT / "results/uo_study/vlm_scored.csv").open() as source:
        previous = {
            r["cell_id"]: int(r["native_frozen"]) for r in csv.DictReader(source)
        }
    for row in records:
        if row["method"] == "chipsuite" and row["alarm"] != previous[row["cell_id"]]:
            raise ValueError(f"Native check failed on {row['cell_id']}")
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "frame_detection.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    report = dict(
        scope="24 previously studied native pairs (six confirmed functional mismatches, 18 nominal positions), one 90 nm die",
        protocol="For every arm, crop both the query and its fixed training reference on original TIFFs. No cell resizing or model-specific threshold. Keep upstream grayscale/via sweep and thresholds; reconstruct native boxed decisions independently of labels.",
        interpretation="The native matching sweep assumes the protocol's 30-pixel vertical context on either side. The initial-box arm measures these unchanged settings applied to a shorter GDS crop.",
        thresholds=dict(
            grayscale_strictly_greater=image_threshold,
            via_strictly_greater=via_threshold,
        ),
        chipsuite_commit=COMMIT,
        methods=summary,
    )
    (args.output / "frame_detection_summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
