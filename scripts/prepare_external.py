"""Reconcile the independent DAFT 90 nm positives with the Edmond GDS.

This is a supplementary case-enriched evaluation set. Its six tiles were
selected from the authors' verification identifiers. Labels never enter fitting.
Source notebook and identifier interpretation are described in data/SOURCES.md.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from prepare_data import (
    DATA, build_crops, read_directory, read_small_archives, retrieve_tile, tile_plan,
)

# (0-based MIST column, row): (expected GDS type, published DAFT tile index).
AUTHOR_LABELS = {
    (10, 11): ("SW", 224), (37, 10): ("TW", 406), (37, 17): ("UO", 312),
    (11, 25): ("UY", 407), (28, 29): ("HO", 336), (34, 37): ("TS", 449),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    raw = args.data_dir / "raw"
    (raw / "tiles").mkdir(parents=True, exist_ok=True)
    tiles = read_small_archives(raw)
    entries = read_directory(raw)
    selected = [entries["90nm/tiles/" + tiles[x, y][0]] for x, y in AUTHOR_LABELS]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda entry: retrieve_tile(raw, entry), selected))
    plan = [("external", x, y) for x, y in AUTHOR_LABELS]
    build_crops(args.data_dir, tiles, plan, prefix="external_",
                ignore_tiles=tile_plan(), author_labels=AUTHOR_LABELS)


if __name__ == "__main__":
    main()
