# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = ["numpy==1.23.0", "gdspy==1.6.11", "imutils==0.5.4", "opencv-python-headless==4.6.0.66"]
# ///
"""Create four blinded contact sheets with 24 matched pairs from native 90 nm SEM crops."""

import argparse
import contextlib
import csv
import gzip
import os
import random
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from full_chipsuite import (
    OUTPUT,
    RAW,
    ROOT,
    geometry,
    grid,
    hough_path,
    inventory,
    upstream,
)
from full_chipsuite_score import rois

SEED = 904713


def select(geo):
    with (ROOT / "data/confirmed_cases.csv").open() as stream:
        changed = {
            int(r["cell_id"][3:]): r
            for r in csv.DictReader(stream)
            if r["change_kind"] == "functional"
        }
    with (OUTPUT / "baseline_references.csv").open() as stream:
        frozen = {
            r["orientation_key"]: (int(r["cell_id"][3:]), r["tile"])
            for r in csv.DictReader(stream)
            if r["policy"] == "frozen"
        }
    types = {int(geo["key"][idx]) for idx in changed}
    by_type = defaultdict(list)
    observed = {}
    with np.load(OUTPUT / "baseline_flags.npz", allow_pickle=False) as archive:
        scorable = np.isfinite(archive["frozen_alarm"])
        tiles, tile_id = archive["tile_names"], archive["observed_tile"]
    with gzip.open(ROOT / "data/full_chip/cells.csv.gz", "rt") as stream:
        for r in csv.DictReader(stream):
            i = int(r["row_id"])
            k = int(geo["key"][i])
            if k not in types or r["fresh"] != "1" or not scorable[i]:
                continue
            observed[i] = (str(tiles[tile_id[i]]), r["cell_type"], r["orientation"])
            if (
                r["is_known_functional_change"] == "0"
                and r["is_known_filler_change"] == "0"
            ):
                by_type[k].append(i)
    rng = random.Random(SEED)
    selected, selected_ids = [], set()
    for i in sorted(changed):
        k = int(geo["key"][i])
        ref, tile = frozen[geo["keys"][k]]
        if observed[i][0] != changed[i]["tile"]:
            raise ValueError(f"The native view for {i} is not the published tile")
        controls = rng.sample(
            [j for j in by_type[k] if j not in selected_ids and j != ref], 3
        )
        for j in [i, *controls]:
            name, cell_type, orient = observed[j]
            selected.append(
                dict(
                    id=j,
                    ref=ref,
                    tile=name,
                    ref_tile=tile,
                    cell_type=cell_type,
                    orientation=orient,
                    changed=int(j in changed),
                )
            )
            selected_ids.add(j)
    if len(selected_ids) != 24 or sum(r["changed"] for r in selected) != 6:
        raise ValueError(
            "Expected six known changes and 18 distinct nominal placements"
        )
    rng.shuffle(selected)
    return selected, changed


def original_crops(selected, geo):
    st = grid()
    plan = inventory(geo, st)
    if not all(hough_path(*pos).is_file() for pos in plan):
        raise ValueError("The full-chip native Hough cache is required")
    requested = defaultdict(set)
    for r in selected:
        requested[r["tile"]].add(r["id"])
        requested[r["ref_tile"]].add(r["ref"])
    locations = rois(geo, st, plan, partial=True)
    pixels, boxes = {}, {}
    for pos, items in locations.items():
        tile = plan[pos][0]
        if tile not in requested:
            continue
        img = cv2.imread(str(RAW / "tiles" / tile), cv2.IMREAD_GRAYSCALE)
        for i, x, y, x1, y1 in items.get("std", ()):
            i = int(i)
            if i in requested[tile]:
                pixels[i] = img[y:y1, x:x1].copy()
                boxes[i] = list(map(int, (x, y, x1, y1)))
    if len(pixels) != sum(map(len, requested.values())):
        raise ValueError("Could not reconstruct every designated TIFF crop")
    return pixels, boxes


def label(canvas, value, xy, scale):
    cv2.putText(canvas, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, 236, 1, cv2.LINE_AA)


def contact_sheet(entries, pixels, start, w, h):
    # The same raw axes, orientation key and 1:1 native scale within each pair.
    # No resizing, histogram transform, inferred alignment, masks or overlays.
    left, top, gap, footer = 10, 52, 12, 12
    card_w, card_h = 2 * w + gap + 2 * left, h + top + footer
    out = np.full((3 * card_h, 2 * card_w), 31, np.uint8)
    for k, item in enumerate(entries):
        card_x, card_y = (k % 2) * card_w, (k // 2) * card_h
        label(out, f"{start + k + 1:02d}", (card_x + left, card_y + 21), 0.60)
        for col, field in enumerate(["id", "ref"]):
            img = pixels[item[field]]
            ih, iw = img.shape
            cell_x = card_x + left + col * (w + gap)
            label(out, str(col + 1), (cell_x + (w - 10) // 2, card_y + 43), 0.50)
            x, y = cell_x + (w - iw) // 2, card_y + top + (h - ih) // 2
            out[y : y + ih, x : x + iw] = img
        if k % 2 == 0:
            cv2.line(
                out,
                (card_x + card_w - 1, card_y + 10),
                (card_x + card_w - 1, card_y + card_h - 10),
                74,
                1,
            )
        if k // 2 < 2:
            cv2.line(
                out,
                (card_x + left, card_y + card_h - 1),
                (card_x + card_w - left, card_y + card_h - 1),
                74,
                1,
            )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "results/uo_study")
    args = p.parse_args()
    blind = args.output / "vlm_blind"
    blind.mkdir(parents=True, exist_ok=True)
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        upstream()
        geo = geometry()
        selected, changed = select(geo)
        pixels, boxes = original_crops(selected, geo)
    for i, r in changed.items():
        x, y, w, h = [
            int(r[k])
            for k in [
                "paper_patch_x",
                "paper_patch_y",
                "paper_patch_width",
                "paper_patch_height",
            ]
        ]
        if boxes[i] != [x, y, x + w, y + h]:
            raise ValueError("Published panel crop mismatch")
    h = max(a.shape[0] for a in pixels.values())
    w = max(a.shape[1] for a in pixels.values())
    key = []
    for start in range(0, len(selected), 6):
        entries = selected[start : start + 6]
        filename = f"set{start // 6 + 1}.png"
        sheet = contact_sheet(entries, pixels, start, w, h)
        if not cv2.imwrite(str(blind / filename), sheet):
            raise OSError("Could not write " + filename)
        stored = cv2.imread(str(blind / filename), cv2.IMREAD_GRAYSCALE)
        if not np.array_equal(stored, sheet):
            raise ValueError("Sheet failed a PNG read-back check")
        for k, r in enumerate(entries):
            key.append(
                dict(
                    pair=f"{start + k + 1:02d}",
                    sheet=filename,
                    published_change=r["changed"],
                    cell_id=f"90-{r['id']:06d}",
                    expected_gds_type=r["cell_type"],
                    orientation=r["orientation"],
                    frozen_reference_id=f"90-{r['ref']:06d}",
                    query_tile=r["tile"],
                    query_box_xyxy=" ".join(map(str, boxes[r["id"]])),
                    reference_tile=r["ref_tile"],
                    reference_box_xyxy=" ".join(map(str, boxes[r["ref"]])),
                )
            )
    with (args.output / "vlm_key.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=key[0])
        writer.writeheader()
        writer.writerows(key)
    print(f"Wrote four blind sheets of shape {sheet.shape} and a separate key.")


if __name__ == "__main__":
    main()
