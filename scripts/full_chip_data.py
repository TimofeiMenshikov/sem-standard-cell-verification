"""Build a one-row-per-placement 90 nm SEM corpus, including the tile overlaps.

Run plan, download, extract in order. Download and extraction may also run in
parallel (`extract --follow`). A ready marker is published after all pixels
for that primary tile have been written. The final array is in GDS order.
"""

import argparse
import hashlib
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
import time
import zipfile
import re
import zlib

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from expand_training import download_tile
from prepare_data import (
    ARCHIVE_ID,
    DATA,
    SMALL_ARCHIVES,
    load_placements,
    read_directory,
    read_small_archives,
    tile_origin,
)

SIDE = 4096
GUARD = 10
ARCHIVES = [
    ("cells.csv", "cells.npz"),
    ("expanded/train_extra.csv", "expanded/train_extra.npz"),
    ("external_cells.csv", "external_cells.npz"),
]


def tile_grid(raw):
    # Other stages may read the checked GDS concurrently. Read the cached
    # MIST map without unpacking or overwriting that GDS on every invocation.
    with zipfile.ZipFile(raw / "stitching.zip") as archive:
        lines = archive.read("90nm/img-global-positions-0.txt").decode().splitlines()
    pattern = re.compile(
        r"file: (.*?); .*?position: \((\d+), (\d+)\); grid: \((\d+), (\d+)\);"
    )
    tiles = {}
    for line in lines:
        name, px, py, col, row = pattern.fullmatch(line).groups()
        tiles[int(col), int(row)] = (name, int(px), int(py))
    w = max(x for x, _ in tiles) + 1
    h = max(y for _, y in tiles) + 1
    return pd.DataFrame(
        [
            {
                "tile": tiles[col, row][0],
                "grid_x": col,
                "grid_y": row,
                "px": tile_origin(tiles, col, row, w, h)[0],
                "py": tiles[col, row][2],
            }
            for col, row in sorted(tiles, key=lambda xy: xy[::-1])
        ]
    )


def published_fillers(path, names):
    rows = pd.read_csv(path, keep_default_na=False)
    if (
        set(rows.panel) != {1, 2, 3, 4}
        or not rows.row_id.is_unique
        or not rows.max_pixel_error.eq(0).all()
        or len(rows) != 4
    ):
        raise ValueError(
            "Expected the four distinct, pixel-verified filler substitutions"
        )
    ids = rows.row_id.to_numpy()
    if not (
        np.array_equal(names[ids], rows.cell_type.to_numpy())
        and rows.cell_type.str.startswith("FILL_").all()
        and (rows.cell_id == rows.row_id.map(lambda i: f"90-{i:06d}")).all()
    ):
        raise ValueError("Published filler identifications disagree with the GDS")
    return ids


def save_metadata(frame, out):
    path = out / "cells.partial.csv.gz"
    frame.to_csv(
        path,
        index=False,
        compression={"method": "gzip", "compresslevel": 2, "mtime": 0},
    )
    path.replace(out / "cells.csv.gz")


def prepare(base):
    out = base / "full_chip"
    out.mkdir(exist_ok=True)
    raw = base / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if not (raw / "90nm.gds").is_file() or not (raw / "stitching.zip").is_file():
        read_small_archives(raw)
    grid = tile_grid(raw)
    boxes, extent, names, angle, reflect, origin = load_placements(raw / "90nm.gds")
    n = len(names)
    centers = (extent[:, :2] + extent[:, 2:]) / 2
    xy_tree = cKDTree(centers)
    old = pd.concat([pd.read_csv(base / f, keep_default_na=False) for f, _ in ARCHIVES])
    old_ids = old.cell_id.str[3:].astype(int).to_numpy()
    assert old.cell_id.is_unique
    tile_idx = {tile: i for i, tile in enumerate(grid.tile)}
    old_areas = set(old.tile)
    fitted_areas = set(old.loc[old.split.isin(["train", "val"]), "tile"])
    assigned = np.full(n, -1, np.int32)
    margin = np.full(n, -np.inf)
    fresh = np.ones(n, bool)
    new_area = np.ones(n, bool)
    guard_radius = np.max((extent[:, 2:] - extent[:, :2]) / 2.0) + SIDE / 2 + GUARD + 1
    for i, tile in enumerate(grid.itertuples()):
        px, py = tile.px, tile.py
        ids = np.asarray(
            xy_tree.query_ball_point(
                [px + SIDE / 2, py + SIDE / 2], guard_radius, p=np.inf
            ),
            int,
        )
        if not len(ids):
            continue
        x0, y0, x1, y1 = extent[ids].T
        # Any placement touching a previously used SEM footprint is excluded
        # from the strict spatial evaluation, even if its chosen TIFF is new.
        if tile.tile in old_areas:
            touch = (
                (x1 >= px - GUARD)
                & (x0 <= px + SIDE + GUARD)
                & (y1 >= py - GUARD)
                & (y0 <= py + SIDE + GUARD)
            )
            new_area[ids[touch]] = False
            if tile.tile in fitted_areas:
                fresh[ids[touch]] = False
        center_in = (
            (centers[ids, 0] >= px)
            & (centers[ids, 0] < px + SIDE)
            & (centers[ids, 1] >= py)
            & (centers[ids, 1] < py + SIDE)
        )
        m = np.minimum.reduce([x0 - px, y0 - py, px + SIDE - x1, py + SIDE - y1])
        choose = center_in & (m > margin[ids])
        assigned[ids[choose]] = i
        margin[ids[choose]] = m[choose]
    if (assigned < 0).any():
        raise ValueError(
            f"{sum(assigned < 0)} placements have no SEM tile for their center"
        )
    # Preserve all previously measured instances, including the paper examples.
    assigned[old_ids] = old.tile.map(tile_idx).to_numpy()
    tile = grid.iloc[assigned].reset_index(drop=True)
    px, py = tile.px.to_numpy(), tile.py.to_numpy()
    rawbox = np.rint(extent - np.stack((px, py, px, py), axis=1)).astype(int)
    trim = np.rint((rawbox[:, 2] - rawbox[:, 0]) * 0.10).astype(int)
    xr, yr, xt, yt = rawbox.T.copy()
    xr += trim
    xt -= trim
    old_split = np.full(n, "", object)
    old_split[old_ids] = old.split.to_numpy()
    is_func = np.zeros(n, bool)
    is_fill = np.zeros(n, bool)
    cases = pd.read_csv(base / "confirmed_cases.csv")
    for code, flag in [("functional", is_func), ("filler", is_fill)]:
        flag[cases.loc[cases.change_kind == code, "cell_id"].str[3:].astype(int)] = True
    filler_list = out / "confirmed_fillers.csv"
    if filler_list.exists():
        is_fill[published_fillers(filler_list, names)] = True
    frame = pd.DataFrame(
        {
            "row_id": np.arange(n),
            "cell_id": [f"90-{i:06d}" for i in range(n)],
            "cell_type": names,
            "old_split": old_split,
            "split": np.where(
                old_split != "",
                old_split,
                np.where(fresh, "holdout", "near_train_or_val"),
            ),
            "fresh": fresh.astype(int),
            "new_area": new_area.astype(int),
            "tile": tile.tile,
            "width_um": np.round(boxes[:, 1, 0] - boxes[:, 0, 0], 3),
            "height_um": np.round(boxes[:, 1, 1] - boxes[:, 0, 1], 3),
            "orientation": np.where(
                angle == 0,
                np.where(reflect, "MX", "R0"),
                np.where(reflect, "MY", "R180"),
            ),
            "grid_x": tile.grid_x,
            "grid_y": tile.grid_y,
            "x0": xr,
            "y0": yr,
            "x1": xt,
            "y1": yt,
            "gds_x_um": np.round(boxes[:, 0, 0], 3),
            "gds_y_um": np.round(boxes[:, 0, 1], 3),
            "origin_x_um": np.round(origin[:, 0], 3),
            "origin_y_um": np.round(origin[:, 1], 3),
            "rotation_deg": angle,
            "x_reflection": reflect.astype(int),
            "is_filler": np.char.startswith(names, "FILL_").astype(int),
            "is_known_functional_change": is_func.astype(int),
            "is_known_filler_change": is_fill.astype(int),
            "mosaic_crop": ((xr < 0) | (yr < 0) | (xt > SIDE) | (yt > SIDE)).astype(
                int
            ),
            "has_image": 1,
        }
    )
    for col in ["cell_id", "tile", "x0", "y0", "x1", "y1", "cell_type", "orientation"]:
        if not np.array_equal(frame[col].to_numpy()[old_ids], old[col].to_numpy()):
            raise ValueError(f"Legacy geometry mismatch in {col}")
    # Some original fields include silicon in their margins but are never the
    # best primary field for a placement. They can supply pixels across seams.
    a, b = extent[:, :2].min(axis=0)
    c, d = extent[:, 2:].max(axis=0)
    grid = grid[
        (grid.px + SIDE >= a) & (grid.px <= c) & (grid.py + SIDE >= b) & (grid.py <= d)
    ].copy()
    grid["placements"] = grid.tile.map(frame.tile.value_counts()).fillna(0).astype(int)
    required = set(frame.tile)
    stitch = frame.loc[frame.mosaic_crop == 1]
    for r in stitch.itertuples():
        tx, ty = px[r.row_id], py[r.row_id]
        overlap = (
            (grid.px + SIDE > tx + r.x0)
            & (grid.px < tx + r.x1)
            & (grid.py + SIDE > ty + r.y0)
            & (grid.py < ty + r.y1)
        )
        required.update(grid.loc[overlap, "tile"])
    grid["crop_required"] = grid.tile.isin(required).astype(int)
    grid.to_csv(out / "tiles.csv", index=False)
    save_metadata(frame, out)
    print(
        f"{len(frame):,} placements, {len(grid)} chip fields, {len(required)} needed for crops, {len(stitch)} need a stitched crop, {fresh.sum():,} independent from train/validation footprints.",
        flush=True,
    )


def download(base, workers):
    raw = base / "raw"
    (raw / "tiles").mkdir(parents=True, exist_ok=True)
    entries = read_directory(raw)
    files = pd.read_csv(base / "full_chip/tiles.csv").tile.tolist()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {
            pool.submit(download_tile, raw, entries["90nm/tiles/" + name]): name
            for name in files
        }
        errors = []
        for job in as_completed(jobs):
            try:
                job.result()
            except Exception as exc:
                print(f"{jobs[job]}: {exc}", flush=True)
                errors.append(jobs[job])
        if errors:
            raise OSError(f"{len(errors)} tiles unavailable. Rerun to resume.")


def extract_arrays(base, follow):
    out = base / "full_chip"
    grid = pd.read_csv(out / "tiles.csv").set_index("tile")
    meta = pd.read_csv(
        out / "cells.csv.gz",
        usecols=[
            "row_id",
            "tile",
            "x0",
            "y0",
            "x1",
            "y1",
            "rotation_deg",
            "x_reflection",
            "mosaic_crop",
            "has_image",
        ],
    )
    source = base / "raw/tiles"
    path = out / "images.npy"
    markers = out / "ready"
    markers.mkdir(exist_ok=True)
    if not path.exists():
        for marker in markers.glob("*.ready"):
            marker.unlink()
    images = np.lib.format.open_memmap(
        path,
        mode="r+" if path.exists() else "w+",
        dtype="uint8",
        shape=(len(meta), 32, 64),
    )
    if images.shape != (len(meta), 32, 64) or images.dtype != np.uint8:
        raise ValueError("Existing pixel array has incompatible shape")
    rows = meta.groupby("tile", sort=True).indices
    groups = {
        t: ids
        for t, ids in rows.items()
        if not (markers / (Path(t).stem + ".ready")).exists()
    }
    coords = meta[["x0", "y0", "x1", "y1"]].to_numpy()
    angles = meta.rotation_deg.to_numpy()
    refl = meta.x_reflection.to_numpy()
    mosaic = meta.mosaic_crop.to_numpy()

    def adjacent(t, ids):
        px, py = grid.loc[t, ["px", "py"]].astype(int).tolist()
        deps = {t}
        neighbors = {}
        for idx in ids[mosaic[ids].astype(bool)]:
            x0, y0, x1, y1 = coords[idx] + [px, py, px, py]
            eligible = grid[
                (grid.px + SIDE > x0)
                & (grid.px < x1)
                & (grid.py + SIDE > y0)
                & (grid.py < y1)
            ]
            around = [k for k in eligible.index if k != t]
            neighbors[idx] = around
            deps.update(around)
        return px, py, deps, neighbors

    while groups:
        available = {p.name for p in source.glob("*.tif")}
        previous = len(groups)
        for t, ids in list(groups.items()):
            if t not in available:
                continue
            px, py, deps, neighbors = adjacent(t, ids)
            if not deps <= available:
                continue
            img = cv2.imread(str(source / t), cv2.IMREAD_GRAYSCALE)
            assert img is not None and img.shape == (SIDE, SIDE), t
            nearby = {
                k: cv2.imread(str(source / k), cv2.IMREAD_GRAYSCALE) for k in deps - {t}
            }
            for i in ids:
                x0, y0, x1, y1 = coords[i]
                if mosaic[i]:
                    # Fill from the neighboring observations, then overwrite the
                    # covered region with the canonical tile. All coordinates
                    # use the same integer global MIST registration.
                    global_x, global_y = x0 + px, y0 + py
                    crop = np.empty((y1 - y0, x1 - x0), np.uint8)
                    valid = np.zeros(crop.shape, bool)
                    for k in [*neighbors[i], t]:
                        source_image = img if k == t else nearby[k]
                        assert source_image is not None and source_image.shape == (
                            SIDE,
                            SIDE,
                        ), k
                        ox, oy = grid.loc[k, ["px", "py"]].astype(int).tolist()
                        ex0, ey0 = max(0, ox - global_x), max(0, oy - global_y)
                        ex1, ey1 = (
                            min(x1 - x0, ox + SIDE - global_x),
                            min(y1 - y0, oy + SIDE - global_y),
                        )
                        crop[ey0:ey1, ex0:ex1] = source_image[
                            global_y + ey0 - oy : global_y + ey1 - oy,
                            global_x + ex0 - ox : global_x + ex1 - ox,
                        ]
                        valid[ey0:ey1, ex0:ex1] = True
                    if not valid.all():
                        raise ValueError(f"Missing real SEM pixels in {t} for {i}")
                else:
                    crop = img[y0:y1, x0:x1]
                crop = crop.T
                if angles[i] == 180:
                    crop = crop[::-1, ::-1]
                if refl[i]:
                    crop = crop[::-1, :]
                images[i] = cv2.resize(crop, (64, 32), interpolation=cv2.INTER_AREA)
            images.flush()
            ready = markers / (Path(t).stem + ".ready")
            pending = ready.with_suffix(".partial")
            pending.write_text(f"{len(ids)}\n")
            pending.replace(ready)
            del groups[t]
        if groups and len(groups) == previous:
            if not follow:
                raise OSError(
                    f"Need more raw TIFFs for {len(groups)} fields (use download, then extract --follow)."
                )
            time.sleep(3)
        else:
            print(f"{len(groups)} primary fields left to extract", flush=True)
    for csv_file, npz_file in ARCHIVES:
        old = pd.read_csv(base / csv_file, usecols=["cell_id"])
        index = old.cell_id.str[3:].astype(int).to_numpy()
        with np.load(base / npz_file) as archive:
            existing = archive["images"]
            for j in range(0, len(index), 2000):
                if not np.array_equal(
                    existing[j : j + 2000], images[index[j : j + 2000]]
                ):
                    raise ValueError(
                        f"Prior SEM sample differs in {csv_file} near row {j}"
                    )
    source_counts = {
        "gds_placements": len(meta),
        "source": "https://doi.org/10.17617/3.396Q7I",
        "archive_id": ARCHIVE_ID,
        "real_sem_cells": int(meta.has_image.sum()),
        "primary_fields": len(rows),
        "stitched_crops": int(meta.mosaic_crop.sum()),
        "shape": list(images.shape),
        "dtype": str(images.dtype),
        "all_three_previous_corpora_match_byte_for_byte": True,
        "margin_for_heldout_px": GUARD,
    }
    for p in [out / "cells.csv.gz", out / "images.npy", out / "tiles.csv"]:
        with p.open("rb") as f:
            source_counts[p.name + "_sha256"] = hashlib.file_digest(
                f, "sha256"
            ).hexdigest()
    (out / "provenance.json").write_text(json.dumps(source_counts, indent=2) + "\n")
    (out / "complete.ready").write_text(source_counts["images.npy_sha256"] + "\n")
    print(json.dumps(source_counts, indent=2), flush=True)


def finalize(base):
    """Audit the downloaded archive members, fill the verified truth and seal the corpus."""
    out = base / "full_chip"
    raw = base / "raw"
    if not (out / "complete.ready").is_file():
        raise ValueError("Run extraction through completion before finalizing.")
    grid = pd.read_csv(out / "tiles.csv")
    meta = pd.read_csv(out / "cells.csv.gz", keep_default_na=False)
    count = len(meta)
    ids = published_fillers(out / "confirmed_fillers.csv", meta.cell_type.to_numpy())
    flag = np.zeros(count, dtype=np.uint8)
    flag[ids] = 1
    if not np.array_equal(meta.is_known_filler_change.to_numpy(), flag):
        meta["is_known_filler_change"] = flag
        save_metadata(meta, out)
    if not (
        count == 453850
        and meta.row_id.is_unique
        and np.array_equal(meta.row_id.to_numpy(), np.arange(count))
        and meta.cell_id.is_unique
        and meta.is_known_functional_change.sum() == 6
        and meta.groupby("is_filler").size().to_dict() == {0: 222962, 1: 230888}
    ):
        raise ValueError("Incomplete placement index")
    entries = read_directory(raw)
    for filename, (_, md5) in SMALL_ARCHIVES.items():
        with (raw / filename).open("rb") as stream:
            if hashlib.file_digest(stream, "md5").hexdigest() != md5:
                raise ValueError(f"Corrupt geometry archive {filename}")
    with zipfile.ZipFile(raw / "modified_gds.zip") as archive:
        if archive.read("90nm/90nm.gds") != (raw / "90nm.gds").read_bytes():
            raise ValueError("Unpacked GDS differs from the published archive")
    for tile in grid.tile:
        entry = entries["90nm/tiles/" + tile]
        path = raw / "tiles" / tile
        if (
            path.stat().st_size != entry.file_size
            or zlib.crc32(path.read_bytes()) != entry.CRC
        ):
            raise ValueError(f"Corrupt Edmond archive member {tile}")
    images = np.load(out / "images.npy", mmap_mode="r")
    for start in range(0, count, 1024):
        if not (np.ptp(images[start : start + 1024], axis=(1, 2)) > 0).all():
            raise ValueError(f"A constant or missing SEM crop was found near {start}")
    provenance = json.loads((out / "provenance.json").read_text())
    provenance.update(
        source_tiles_crc32_checked=len(grid),
        confirmed_functional_changes=6,
        confirmed_filler_changes=4,
        all_crops_have_signal=True,
        all_gds_ids_accounted_for=True,
        independent_placements=int(meta.fresh.sum()),
        independent_functional=int(((meta.fresh == 1) & (meta.is_filler == 0)).sum()),
        independent_fillers=int(((meta.fresh == 1) & (meta.is_filler == 1)).sum()),
        process_nm=90,
        physical_chips=1,
        license="CC BY 4.0",
    )
    for name in ["cells.csv.gz", "confirmed_fillers.csv", "tiles.csv", "images.npy"]:
        with (out / name).open("rb") as f:
            provenance[name + "_sha256"] = hashlib.file_digest(f, "sha256").hexdigest()
    prov_path = out / "provenance.json"
    prov_path.write_text(json.dumps(provenance, indent=2) + "\n")
    with prov_path.open("rb") as f:
        (out / "verified.ready").write_text(
            hashlib.file_digest(f, "sha256").hexdigest() + "\n"
        )
    print(json.dumps(provenance, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["plan", "download", "extract", "finalize"])
    p.add_argument("--data-dir", type=Path, default=DATA)
    p.add_argument("--workers", type=int, default=36)
    p.add_argument("--follow", action="store_true")
    args = p.parse_args()
    if args.stage == "plan":
        prepare(args.data_dir)
    elif args.stage == "download":
        download(args.data_dir, args.workers)
    elif args.stage == "extract":
        extract_arrays(args.data_dir, args.follow)
    else:
        finalize(args.data_dir)


if __name__ == "__main__":
    main()
