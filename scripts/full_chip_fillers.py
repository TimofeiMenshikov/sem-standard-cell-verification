"""Identify the four published filler substitutions by exact image and GDS matches."""

import argparse
import csv
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from expand_training import exact_filler_matches, filler_queries
from prepare_data import DATA, load_placements, read_small_archives, tile_origin


def identify(hits, raw):
    tiles = read_small_archives(raw)
    positions = {t[0]: xy for xy, t in tiles.items()}
    width = max(x for x, _ in tiles) + 1
    height = max(y for _, y in tiles) + 1
    _, bounds, types, _, _, _ = load_placements(raw / "90nm.gds")
    records = {}
    for hit in hits:
        col, row = positions[hit["tile"]]
        gx, gy = tile_origin(tiles, col, row, width, height)
        cx = gx + hit["x"] + hit["width"] / 2
        cy = gy + hit["y"] + hit["height"] / 2
        ids = np.flatnonzero((bounds[:, 0] <= cx) & (cx < bounds[:, 2]) &
                             (bounds[:, 1] <= cy) & (cy < bounds[:, 3]))
        if len(ids) != 1 or not types[ids[0]].startswith("FILL_"):
            raise ValueError(f"Ambiguous published panel {hit} at {(cx, cy)}: {ids}")
        idx = ids.item()
        record = dict(row_id=idx, cell_id=f"90-{idx:06d}", cell_type=types[idx], **hit)
        key = hit["panel"]
        if key in records and records[key]["row_id"] != idx:
            raise ValueError(f"Two GDS positions match paper panel {key}")
        records[key] = record
    if set(records) != {1, 2, 3, 4} or len({r["row_id"] for r in records.values()}) != 4:
        raise ValueError("Four distinct paper panels and physical cells are required")
    if records[1]["cell_id"] != "90-283878":
        raise ValueError("Published demo positive did not reproduce")
    return [records[k] for k in sorted(records)]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--cache", type=Path, default=Path("tmp/full_chip/filler_search.json"))
    p.add_argument("--follow", action="store_true", help="Also search TIFFs as they arrive")
    args = p.parse_args()
    raw = args.data_dir / "raw"
    csv_path = args.data_dir / "full_chip" / "confirmed_fillers.csv"
    args.cache.parent.mkdir(parents=True, exist_ok=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.setNumThreads(1)
    patches = filler_queries(raw)
    states = json.loads(args.cache.read_text()) if args.cache.exists() else {}
    while True:
        pending = [f for f in sorted((raw / "tiles").glob("*.tif")) if f.name not in states]
        with ThreadPoolExecutor(max_workers=2) as pool:
            for f, hits in zip(pending, pool.map(lambda f: exact_filler_matches(f, patches), pending)):
                states[f.name] = hits
        if pending:
            tmp = args.cache.with_suffix(".tmp")
            tmp.write_text(json.dumps(states))
            tmp.replace(args.cache)
        hits = [h for group in states.values() for h in group]
        if pending:
            print(f"{len(states)} TIFFs searched; exact panels {sorted({h['panel'] for h in hits})}", flush=True)
        if len({h["panel"] for h in hits}) == 4:
            records = identify(hits, raw)
            tmp = csv_path.with_suffix(".tmp")
            with tmp.open("w", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=records[0])
                writer.writeheader()
                writer.writerows(records)
            tmp.replace(csv_path)
            print(records, flush=True)
            return
        if not args.follow or ((csv_path.parent / "complete.ready").exists() and not pending):
            raise SystemExit("Some paper panels have not yet been located on the available TIFFs")
        time.sleep(20)


if __name__ == "__main__":
    main()
