# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = ["numpy==1.23.0", "gdspy==1.6.11", "imutils==0.5.4", "opencv-python-headless==4.6.0.66"]
# ///
"""Pair coarse project boxes and native ChipSuite boxes for the same physical cell and TIFF."""

import contextlib
import csv
import gzip
import io
from itertools import combinations
import json
import os
import random
from collections import Counter, defaultdict

from full_chipsuite import COMMIT, ROOT, geometry, grid, hough_path, inventory, upstream
from full_chipsuite_score import rois

OUT = ROOT / "results/frame_study"
BBOX = ["x0", "y0", "x1", "y1"]
TARGET = ["target_" + name for name in BBOX]
GUARD = 160
SIDE = 4096
CAP = {"train": 140, "val": 180, "test": 72, "reference": 1}
SEED = 48671
FIELDS = [
    "row_id",
    "cell_id",
    "tile",
    "grid_x",
    "grid_y",
    "cell_type",
    "orientation",
    "split",
    "known_change",
    *BBOX,
    *TARGET,
]


def read_csv(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="") as src:
        yield from csv.DictReader(src)


def adjacent(a, b):
    return max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= 1


def assign_fields(origin, train_fields, val_fields, card_test, card_ref):
    # Old training/validation fields are already disjoint. Reserve all previously
    # published cards and restrict the additional test fields before inspecting labels.
    test = set(card_test) | {
        f for f in origin if not any(adjacent(f, g) for g in train_fields | val_fields)
    }
    train = {f for f in train_fields if not any(adjacent(f, g) for g in test)}
    val = {f for f in val_fields if not any(adjacent(f, g) for g in test)}
    groups = {"train": train, "val": val, "test": test, "reference": card_ref - train}
    if train & val or train & test or val & test:
        raise ValueError("A TIFF was assigned to multiple splits")
    # Guard the complete input context against true MIST rectangles, including
    # the small corner overlap of two fields that contain compulsory cards.
    neighbors = {}
    for split, fields in groups.items():
        others = set.union(*(g for name, g in groups.items() if name != split))
        for f in fields:
            x, y = origin[f]
            neighbors[f] = [
                (ox - x, oy - y)
                for g in others
                for ox, oy in [origin[g]]
                if abs(x - ox) < SIDE and abs(y - oy) < SIDE
            ]
    return {f: s for s, fields in groups.items() for f in fields}, neighbors


def within_guard(box, target, neighbors):
    x0 = max(0, min(box[0], target[0]) - GUARD)
    y0 = max(0, min(box[1], target[1]) - GUARD)
    x1 = min(SIDE, max(box[2], target[2]) + GUARD)
    y1 = min(SIDE, max(box[3], target[3]) + GUARD)
    return all(
        x1 <= x or x0 >= x + SIDE or y1 <= y or y0 >= y + SIDE for x, y in neighbors
    )


def main():
    cells_path = ROOT / "data/full_chip/cells.csv.gz"
    tiles = list(read_csv(ROOT / "data/full_chip/tiles.csv"))
    tile_field = {t["tile"]: (int(t["grid_x"]), int(t["grid_y"])) for t in tiles}
    origin = {tile_field[t["tile"]]: (int(t["px"]), int(t["py"])) for t in tiles}
    old_train = set()
    old_val = set()
    for path in (ROOT / "data/cells.csv", ROOT / "data/expanded/train_extra.csv"):
        for cell in read_csv(path):
            if cell["split"] == "train":
                old_train.add(tile_field[cell["tile"]])
            elif cell["split"] == "val":
                old_val.add(tile_field[cell["tile"]])
    cards = list(read_csv(ROOT / "results/uo_study/vlm_key.csv"))
    queries = {r["cell_id"]: r["query_tile"] for r in cards}
    references = {r["frozen_reference_id"]: r["reference_tile"] for r in cards}
    compulsory = queries | references
    parts, neighbors = assign_fields(
        origin,
        old_train,
        old_val,
        {tile_field[t] for t in queries.values()},
        {tile_field[t] for t in references.values()},
    )
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        upstream()
        geom, st = geometry(), grid()
        plan = inventory(geom, st)
        if not all(hough_path(*pos).is_file() for pos in plan):
            raise FileNotFoundError(
                "Run scripts/full_chipsuite.py --stage hough first."
            )
        native = rois(geom, st, plan, partial=True)
    by_tile = {
        f: {
            int(i): (int(x0), int(y0), int(x1), int(y1))
            for i, x0, y0, x1, y1 in rows.get("std", ())
        }
        for f, rows in native.items()
        if f in parts
    }
    pool = defaultdict(list)
    for row in read_csv(cells_path):
        f = tile_field[row["tile"]]
        split = parts.get(f)
        if split is None or row["mosaic_crop"] == "1" or row["is_filler"] == "1":
            continue
        if split in ("train", "val") and row["split"] != split:
            continue
        if split == "reference" and row["cell_id"] not in references:
            continue
        if split == "test" and row["fresh"] != "1":
            continue
        i = int(row["row_id"])
        target = by_tile.get(f, {}).get(i)
        if target is None:
            continue
        # The GDS crop in the original full-chip dataset is already trimmed.
        # Neither this crop nor the teacher box is inverse-oriented or rescaled.
        coarse = tuple(int(row[n]) for n in BBOX)
        if (
            min(coarse) < 0
            or max(coarse) > SIDE
            or not within_guard(coarse, target, neighbors[f])
        ):
            continue
        assert plan[f][0] == row["tile"] and i == int(row["cell_id"][3:])
        out = {k: row[k] for k in ("cell_id", "tile", "cell_type", "orientation")}
        out.update(
            row_id=i,
            grid_x=f[0],
            grid_y=f[1],
            split=split,
            known_change=int(row["is_known_functional_change"]),
        )
        out.update(zip(BBOX, coarse))
        out.update(zip(TARGET, target))
        pool[f].append(out)
    sample, totals = [], Counter()
    for f, rows in sorted(pool.items()):
        compulsory_rows = [r for r in rows if r["cell_id"] in compulsory]
        ordinary = [r for r in rows if r["cell_id"] not in compulsory]
        split = parts[f]
        totals[split] += len(rows)
        n = min(len(ordinary), CAP[split] - len(compulsory_rows))
        rng = random.Random(f"{SEED}-{f[0]}-{f[1]}")
        sample.extend(compulsory_rows + rng.sample(ordinary, n))
    sample.sort(key=lambda r: r["row_id"])
    by_id = {r["cell_id"]: r for r in sample}
    if len(by_id) != len(sample):
        raise ValueError("Repeated physical cell in frame manifest")
    for cid, filename in compulsory.items():
        row = by_id[cid]
        allowed = {"test"} if cid in queries else {"train", "reference"}
        if row["tile"] != filename or row["split"] not in allowed:
            raise ValueError("Bad card assignment: " + cid)
    for card in cards:
        for id_column, geometry_column in (
            ("cell_id", "query_box_xyxy"),
            ("frozen_reference_id", "reference_box_xyxy"),
        ):
            expected = [int(x) for x in card[geometry_column].split()]
            if [by_id[card[id_column]][k] for k in TARGET] != expected:
                raise ValueError("Native geometry disagrees with blind card")
    positives = {r["cell_id"] for r in sample if r["known_change"]}
    published = {
        r["cell_id"]: r
        for r in read_csv(ROOT / "data/confirmed_cases.csv")
        if r["change_kind"] == "functional"
    }
    if positives != published.keys() or len(positives) != 6:
        raise ValueError("Known positives are missing")
    for cid, case in published.items():
        x, y, w, h = (
            int(case[k])
            for k in (
                "paper_patch_x",
                "paper_patch_y",
                "paper_patch_width",
                "paper_patch_height",
            )
        )
        expected = [x, y, x + w, y + h]
        if [by_id[cid][k] for k in TARGET] != expected or by_id[cid]["split"] != "test":
            raise ValueError(
                "Published picture and native teacher crop disagree: " + cid
            )
    OUT.mkdir(parents=True, exist_ok=True)
    temporary = OUT / "frame_manifest.partial"
    with (
        open(temporary, "wb") as file,
        gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as gz,
    ):
        with io.TextIOWrapper(gz, encoding="utf-8", newline="") as text:
            w = csv.DictWriter(text, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(sample)
    temporary.replace(OUT / "frame_manifest.csv.gz")
    # This provenance accompanies the exported manifest but is not used as a model input.
    summary = {}
    for split in CAP:
        rows = [r for r in sample if r["split"] == split]
        summary[split] = dict(
            eligible_before_sampling=totals[split],
            cells=len(rows),
            known_changes=sum(r["known_change"] for r in rows),
            tiles=len({r["tile"] for r in rows}),
            types=len({r["cell_type"] for r in rows}),
        )
    overlap = {}
    active = {
        s: {(r["grid_x"], r["grid_y"]) for r in sample if r["split"] == s} for s in CAP
    }
    for a, b in combinations(CAP, 2):
        overlap[a + "_" + b] = sum(
            abs(origin[u][0] - origin[v][0]) < SIDE
            and abs(origin[u][1] - origin[v][1]) < SIDE
            for u in active[a]
            for v in active[b]
        )
        if "reference" not in (a, b) and overlap[a + "_" + b]:
            raise ValueError(
                "Raw TIFF footprints physically overlap in supervised splits"
            )
    provenance = dict(
        raw_tiff_overlap_counts=overlap,
        guarded_patch_overlaps_other_split_fields=0,
        inference_only_references=[
            r["cell_id"] for r in sample if r["split"] == "reference"
        ],
        fields=summary,
        sample_cap_per_tile=CAP,
        seed=SEED,
        split_context_guard_px=GUARD,
        field_assignment="Training/validation from old train/val TIFFs; reserve all 24 preexisting blind cards and their six training references. Additional test fields at Chebyshev grid distance >1 from every old training/validation field. Omit conflicting train/val fields. Mandatory references from conflicting train fields are inference-only. All raw TIFF footprints of training, validation and test samples are pairwise disjoint across these three groups. Each selected pair of boxes expanded by 160 native px (clipped to the own TIFF) is checked against every TIFF footprint in other parts in registered MIST coordinates.",
        natural_coarse="Saved x0,y0,x1,y1 from data/full_chip/cells.csv.gz on its assigned tile; these include project preprocessing width trim. No synthetic jitter.",
        teacher="Native ChipSuite functional ROI (Algorithm 3) on same TIFF reconstructed with cached power lines; weak geometric targets, not independent manual annotations. Right/bottom excluded; coordinates in TIFF axes.",
        chipsuite_commit=COMMIT,
        published_positives_verified=6,
        blind_queries=24,
        frozen_card_references=6,
    )
    (OUT / "frame_data.json").write_text(json.dumps(provenance, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
