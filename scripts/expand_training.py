"""Add 90 nm training tiles; keep the original and external evaluation sets fixed."""
import argparse
import hashlib
import http.client
import struct
import zlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pymupdf
import pandas as pd

from prepare_data import (
    ARCHIVE_ID, DATA, build_crops, fetch, read_directory, read_small_archives, retrieve_tile,
    tile_origin, tile_plan,
)
from prepare_external import AUTHOR_LABELS
from verify_cases import DEMO_TILE, PDF_SHA, PDF_URL, raster, source_file


def extra_plan():
    # Entire tile rectangles must be disjoint, including their overlap margins.
    # Excluding all eight neighboring grid locations gives a full unused grid
    # position between tile centers in at least one direction.
    used = {(x, y) for _, x, y in tile_plan()} | set(AUTHOR_LABELS)
    eligible = [(x, y) for x in range(7, 38) for y in range(8, 38)]
    selected = []
    for x, y in eligible:
        if any((x + dx, y + dy) in used for dx in (-1, 0, 1) for dy in (-1, 0, 1)):
            continue
        selected.append(("train", x, y))
        used.add((x, y))
    return selected


def tile_separation(tiles, plan, immutable):
    w, h = max(x for x, _ in tiles) + 1, max(y for _, y in tiles) + 1
    old = [tile_origin(tiles, x, y, w, h) for x, y in immutable]
    new = [tile_origin(tiles, x, y, w, h) for _, x, y in plan]
    side = 4096
    def gap(a, b):
        # L-infinity distance between closed axis-aligned image footprints.
        return max(abs(a[0] - b[0]) - side, abs(a[1] - b[1]) - side)
    to_old = min(gap(a, b) for a in new for b in old)
    between_new = min(gap(a, b) for i, a in enumerate(new) for b in new[:i])
    if min(to_old, between_new) <= 0:
        raise ValueError("Selected tile footprints overlap.")
    return int(to_old), int(between_new)


def recover_chunked(raw, entry):
    """Recover a large ZIP member after an interrupted HTTP response."""
    base = entry.header_offset
    header = fetch(ARCHIVE_ID, (base, base + 30))
    if header[:4] != b"PK\x03\x04" or entry.compress_type != 8:
        raise ValueError(f"Unsupported member header for {entry.filename}")
    name_len, extra_len = struct.unpack_from("<HH", header, 26)
    name = fetch(ARCHIVE_ID, (base + 30, base + 30 + name_len)).decode()
    if name != entry.filename:
        raise ValueError("ZIP64 directory and local member name disagree.")
    start = base + 30 + name_len + extra_len
    stop = start + entry.compress_size
    step = 1024 * 1024
    spans = [(offset, min(offset + step, stop)) for offset in range(start, stop, step)]
    with ThreadPoolExecutor(max_workers=4) as pool:
        compressed = b"".join(pool.map(lambda span: fetch(ARCHIVE_ID, span), spans))
    decoded = zlib.decompress(compressed, -15)
    if len(decoded) != entry.file_size or zlib.crc32(decoded) != entry.CRC:
        raise ValueError(f"CRC mismatch for {entry.filename}")
    dest = raw / "tiles" / Path(entry.filename).name
    with tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        tmp.write(decoded)
        pending = Path(tmp.name)
    pending.replace(dest)
    print(f"Recovered {dest.name} from small byte ranges.", flush=True)


def download_tile(raw, entry):
    try:
        retrieve_tile(raw, entry)
    except (OSError, http.client.IncompleteRead):
        recover_chunked(raw, entry)


def filler_queries(raw):
    paper = source_file(raw, "puschner-preprint.pdf", PDF_URL, PDF_SHA)
    with pymupdf.open(paper) as doc:
        # Page 17 / Appendix A.1: original 90 nm filler images, before each reference.
        return {panel: raster(doc, obj) for panel, obj in enumerate((98, 100, 102, 104), 1)}


def exact_filler_matches(path, queries):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None or img.shape != (4096, 4096):
        raise ValueError(f"Unexpected SEM frame: {path.name}")
    buf = img.tobytes()
    hits = []
    for panel, patch in queries.items():
        h, w = patch.shape
        mid = h // 2
        anchor = patch[mid, :32].tobytes()
        start = 0
        # A rare exact byte sequence finds candidate offsets cheaply. Verify
        # the complete 2-D patch before reporting an identity.
        while (pos := buf.find(anchor, start)) != -1:
            start = pos + 1
            y, x = divmod(pos, img.shape[1])
            y -= mid
            if (x + w <= img.shape[1] and 0 <= y <= img.shape[0] - h
                    and np.array_equal(img[y:y+h, x:x+w], patch)):
                hits.append({"panel": panel, "tile": path.name, "x": x, "y": y,
                             "width": w, "height": h, "max_pixel_error": 0})
    return hits


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pixel_digests(path):
    with np.load(path, allow_pickle=False) as archive:
        return [hashlib.blake2b(image, digest_size=16).digest() for image in archive["images"]]


def coverage(rows):
    counts = rows.groupby("cell_type").size()
    tiles_by_type = rows.groupby("cell_type").tile.nunique()
    return {
        "cells": int(len(rows)), "fields": int(rows.tile.nunique()),
        "distinct_types": int(len(counts)),
        "types_at_least_10_cells": int((counts >= 10).sum()),
        "types_at_least_10_cells_and_3_tiles": int(((counts >= 10) & (tiles_by_type >= 3)).sum()),
        "types_at_least_10_cells_and_5_tiles": int(((counts >= 10) & (tiles_by_type >= 5)).sum()),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    base = args.data_dir.resolve()
    raw = base / "raw"
    (raw / "tiles").mkdir(parents=True, exist_ok=True)
    tiles = read_small_archives(raw)
    entries = read_directory(raw)
    plan = extra_plan()
    immutable = {(x,y) for _, x,y in tile_plan()} | set(AUTHOR_LABELS)
    to_old, between_new = tile_separation(tiles, plan, immutable)
    selected = [entries["90nm/tiles/" + tiles[x,y][0]] for _,x,y in plan]
    print(f"{len(plan)} independent new fields, {sum(e.compress_size for e in selected)/1e9:.2f} GB compressed; "
          f"nearest old footprint {to_old} px away", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda entry: download_tile(raw, entry), selected))
    if args.download_only:
        return

    queries = filler_queries(raw)
    demo = raw / "tiles" / DEMO_TILE
    if not demo.exists():
        retrieve_tile(raw, entries["90nm/tiles/" + DEMO_TILE])
    if not any(r["panel"] == 1 for r in exact_filler_matches(demo, queries)):
        raise ValueError("Positive control for the published filler-patch audit failed.")
    with ThreadPoolExecutor(max_workers=3) as pool:
        groups = list(pool.map(lambda ent: exact_filler_matches(raw / "tiles" / Path(ent.filename).name, queries),
                               selected))
    matches = [hit for group in groups for hit in group]
    excluded = {hit["tile"] for hit in matches}
    audited_count = len(plan)
    plan = [r for r in plan if tiles[r[1], r[2]][0] not in excluded]
    selected = [ent for ent in selected if Path(ent.filename).name not in excluded]
    to_old, between_new = tile_separation(tiles, plan, immutable)
    print(f"Checked {audited_count} SEM fields against 4 published filler patches; "
          f"{len(excluded)} fields excluded.", flush=True)

    output = base / "expanded"
    output.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output) as temp_dir:
        stage = Path(temp_dir)
        (stage/"raw").symlink_to(raw, target_is_directory=True)
        build_crops(stage, tiles, plan)
        old = pd.read_csv(base/"cells.csv", keep_default_na=False)
        external = pd.read_csv(base/"external_cells.csv", keep_default_na=False)
        add = pd.read_csv(stage/"cells.csv", keep_default_na=False)
        with np.load(stage/"cells.npz", allow_pickle=False) as archive:
            images = archive["images"]
            expected_shape = (len(add), 32, 64)
            if images.shape != expected_shape or images.dtype != np.uint8:
                raise ValueError(f"Invalid crop tensor: {images.shape}, {images.dtype}")
            del images
        fields = json.loads((stage/"tiles.json").read_text())
        all_old_ids = set(old.cell_id) | set(external.cell_id)
        if not (np.array_equal(add.row_id.to_numpy(), np.arange(len(add)))
                and add.cell_id.is_unique and set(add.cell_id).isdisjoint(all_old_ids)
                and add.split.eq("train").all() and len(fields) == len(plan)
                and set(add.tile).isdisjoint(set(old.tile) | set(external.tile))):
            raise ValueError("Expanded training overlap, indexing error or missing fields.")
        if any(f["placements"] == 0 for f in fields):
            raise ValueError("Empty SEM tile within selected circuit interior.")
        oldtrain = old[old.split == "train"]
        combined = pd.concat([oldtrain, add], ignore_index=True)
        for f, e in zip(fields, selected):
            if Path(e.filename).name != f["filename"]:
                raise ValueError("Tile manifest and archive order mismatch.")
            f.update(zip_crc32=f"{e.CRC:08x}", source_bytes=e.file_size)
        meta = {
            "dataset": "Puschner et al., Back-Side SEM Images and Respective Modified GDSII Chip Designs, v1.4",
            "source": "https://doi.org/10.17617/3.396Q7I", "archive_file_id": ARCHIVE_ID,
            "license": "CC BY 4.0", "process_nm": 90, "physical_chips": 1,
            "selection": "MIST grid x=7..37, y=8..37 inclusive. Visit x then y in ascending order; "
                         "skip original 60, external six and eight neighbors of all old and chosen fields. "
                         "Selection uses geometry only.",
            "source_archive_range_payload_bytes": int(sum(ent.compress_size for ent in selected)),
            "paper_patch_audit": {
                "paper": "https://eprint.iacr.org/2022/1720", "sha256": PDF_SHA,
                "reference": "Appendix A.1, four 90 nm observed filler patches",
                "comparison": "exact identity of all raw grayscale pixels",
                "candidate_fields_checked": audited_count, "positive_control_matched": True,
                "excluded_train_fields": sorted(excluded), "exact_matches": matches,
                "limit": "Exact absence excludes these published rasters within the sampled TIFFs only.",
            },
            "footprints_in_aligned_mosaic_px": [4096, 4096],
            "minimum_new_to_initial_or_external_tile_gap_px_linf": to_old,
            "minimum_pairwise_new_tile_gap_px_linf": between_new,
            "overlapping_physical_cell_ids": 0, "data_row_order": "row_id equals NPZ images index",
            "preprocessing": "scripts/prepare_data.py build_crops; GDS labels and canonical 32x64 grayscale crops",
            "coverage_original_train": coverage(oldtrain), "coverage_extension": coverage(add),
            "coverage_combined_train": coverage(combined),
            "unchanged_base_sha256": {p: sha256(base/p) for p in ("cells.csv","cells.npz","external_cells.csv","external_cells.npz")},
            "expanded_sha256": {new: sha256(stage/oldname) for oldname,new in
                                [("cells.csv","train_extra.csv"),("cells.npz","train_extra.npz")]},
            "fields": fields,
        }
        extra_digests = pixel_digests(stage/"cells.npz")
        original_digests = set(pixel_digests(base/"cells.npz")) | set(pixel_digests(base/"external_cells.npz"))
        if len(set(extra_digests)) != len(extra_digests) or not original_digests.isdisjoint(extra_digests):
            raise ValueError("A duplicate pixel array occurs within or across the training extension.")
        meta["duplicate_crop_arrays_within_or_across_extension"] = 0
        (stage/"provenance.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False)+"\n")
        (stage/"verified.ready").write_text(sha256(stage/"provenance.json")+"\n")
        for a,b in [("cells.csv","train_extra.csv"),("cells.npz","train_extra.npz"),("provenance.json","provenance.json"),
                    ("verified.ready","verified.ready")]:
            (stage/a).replace(output/b)
    print(json.dumps(meta["coverage_combined_train"]), flush=True)


if __name__ == "__main__":
    main()
