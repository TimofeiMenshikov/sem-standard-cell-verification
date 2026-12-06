"""Build GDS-labelled 90 nm cell crops from public Edmond tiles.

Only selected ZIP entries are downloaded. The cell split is fixed by tile
column before reading any image. Run from any directory with project deps.
"""
import argparse
import csv
import hashlib
import http.client
import io
import json
import re
import struct
import tempfile
import time
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import gdstk
import numpy as np


DATA = Path(__file__).resolve().parents[1] / "data"
API = "https://edmond.mpg.de/api/access/datafile/"
ARCHIVE_ID = 199836
ARCHIVE_SIZE = 27522743231
SMALL_ARCHIVES = {
    "modified_gds.zip": (199838, "cf6ba95b43da27e1f1b950403db74e7d"),
    "stitching.zip": (199839, "f85a54493b2c225d8c6eb952f24a6a81"),
}
# Interior columns are disjoint between splits, with unused columns in between.
# Rows follow the entire imaged standard-cell area. Indices are 0-based MIST.
COLUMNS = {"train": [9, 12, 15, 18, 20], "val": [23, 26], "test": [29, 32, 35]}
ROWS = [10, 15, 20, 25, 30, 35]
IMAGE_CORNERS = np.float32([[23118, 27288], [141220, 27474],
                            [141051, 145519], [22950, 145322]])


def fetch(file_id, span=None):
    """Retry transient network failures and reject servers ignoring ranges."""
    for attempt in range(4):
        try:
            headers = {}
            if span:
                start, stop = span
                headers["Range"] = f"bytes={start}-{stop - 1}"
            req = urllib.request.Request(API + str(file_id), headers=headers)
            with urllib.request.urlopen(req, timeout=100) as response:
                if span:
                    expected = f"bytes {start}-{stop - 1}/{ARCHIVE_SIZE}"
                    if response.status != 206 or response.headers.get("Content-Range") != expected:
                        raise ValueError(f"Incorrect byte range: {response.headers.get('Content-Range')}")
                content = response.read()
                if span and len(content) != stop - start:
                    raise OSError("Truncated HTTP range")
                return content
        except (OSError, ValueError, http.client.IncompleteRead):
            if attempt == 3:
                raise
            time.sleep(2**attempt)


def read_small_archives(raw):
    for filename, (file_id, checksum) in SMALL_ARCHIVES.items():
        dest = raw / filename
        if not dest.exists() or hashlib.md5(dest.read_bytes()).hexdigest() != checksum:
            content = fetch(file_id)
            if hashlib.md5(content).hexdigest() != checksum:
                raise ValueError(f"MD5 mismatch for {filename}")
            dest.write_bytes(content)
    with zipfile.ZipFile(raw / "modified_gds.zip") as archive:
        (raw / "90nm.gds").write_bytes(archive.read("90nm/90nm.gds"))
    with zipfile.ZipFile(raw / "stitching.zip") as archive:
        coordinates = archive.read("90nm/img-global-positions-0.txt").decode()
    pattern = re.compile(r"file: (.*?); .*?position: \((\d+), (\d+)\); grid: \((\d+), (\d+)\);")
    tiles = {}
    for line in coordinates.splitlines():
        filename, px, py, col, row = pattern.fullmatch(line).groups()
        tiles[int(col), int(row)] = (filename, int(px), int(py))
    return tiles


class TailReader(io.BytesIO):
    """Represent the complete archive with only its cached ZIP64 directory."""
    def __init__(self, content, total):
        super().__init__(content)
        self.offset = total - len(content)

    def tell(self):
        return super().tell() + self.offset

    def seek(self, pos, whence=0):
        if whence == 0:
            pos -= self.offset
            if pos < 0:
                raise ValueError("ZIP directory exceeds the cached range")
        return super().seek(pos, whence) + self.offset


def read_directory(raw):
    path = raw / "90nm-central-directory.bin"
    tail_size = 512 * 1024  # includes the complete ZIP64 central directory
    if not path.exists():
        path.write_bytes(fetch(ARCHIVE_ID, (ARCHIVE_SIZE - tail_size, ARCHIVE_SIZE)))
    with zipfile.ZipFile(TailReader(path.read_bytes(), ARCHIVE_SIZE)) as archive:
        return {entry.filename: entry for entry in archive.infolist()}


def retrieve_tile(raw, entry):
    dest = raw / "tiles" / Path(entry.filename).name
    if dest.exists() and dest.stat().st_size == entry.file_size:
        if zlib.crc32(dest.read_bytes()) == entry.CRC:
            return
    start = entry.header_offset
    # A local ZIP header precedes the compressed data. Our range includes
    # 4 KB of slack for the file name and extra fields of this fixed archive.
    stop = min(ARCHIVE_SIZE, start + entry.compress_size + 4096)
    block = fetch(ARCHIVE_ID, (start, stop))
    if block[:4] != b"PK\x03\x04" or entry.compress_type != zipfile.ZIP_DEFLATED:
        raise ValueError(f"Unexpected ZIP entry: {entry.filename}")
    name_len, extra_len = struct.unpack_from("<HH", block, 26)
    pos = 30 + name_len + extra_len
    if block[30:30 + name_len].decode() != entry.filename or pos > 4096:
        raise ValueError("Central directory and local header disagree")
    content = zlib.decompress(block[pos:pos + entry.compress_size], -15)
    if len(content) != entry.file_size or zlib.crc32(content) != entry.CRC:
        raise ValueError(f"Corrupt tile: {entry.filename}")
    temp = dest.with_suffix(".part")
    temp.write_bytes(content)
    temp.replace(dest)
    print(f"Downloaded {dest.name}", flush=True)


def tile_plan():
    return [(split, x, y) for split, cols in COLUMNS.items() for y in ROWS for x in cols]


def load_placements(gds_file):
    library = gdstk.read_gds(gds_file)
    top, = library.top_level()
    refs = top.references
    names = np.array([ref.cell_name for ref in refs])
    boxes = np.array([ref.bounding_box() for ref in refs])
    angle = np.array([round(np.rad2deg(ref.rotation)) % 360 for ref in refs])
    reflected = np.array([ref.x_reflection for ref in refs])
    if not np.isin(angle, [0, 180]).all() or library.unit != 1e-6:
        raise ValueError("Unexpected GDS units or placement transform")
    # Map the complete set of placed-cell bounds using the R90 convention
    # and four published 90 nm image corners from ChipSuite/run_90nm.py.
    low = boxes[:, 0].min(axis=0)
    high = boxes[:, 1].max(axis=0)
    four = boxes[:, [0, 1, 1, 0]].copy()
    four[:, :, 1] = boxes[:, [0, 0, 1, 1], 1]
    normal = (four - low) / (high - low)
    rotated = np.stack((1 - normal[..., 1], normal[..., 0]), axis=-1)
    square = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    projection = cv2.getPerspectiveTransform(square, IMAGE_CORNERS)
    quad = cv2.perspectiveTransform(rotated.reshape(-1, 1, 2), projection).reshape(-1, 4, 2)
    extent = np.column_stack((quad.min(axis=1), quad.max(axis=1)))
    origins = np.array([ref.origin for ref in refs])
    return boxes, extent, names, angle, reflected, origins


def tile_origin(tiles, col, row, grid_w, grid_h):
    _, px, py = tiles[col, row]
    return round(px - (grid_w - col) * row * 170 / (grid_w * grid_h)), py


def build_crops(data_dir, tiles, plan, prefix="", ignore_tiles=(), author_labels=None):
    raw = data_dir / "raw"
    boxes, extent, names, angles, reflected, origins = load_placements(raw / "90nm.gds")
    grid_w = max(x for x, _ in tiles) + 1
    grid_h = max(y for _, y in tiles) + 1
    excluded_regions = [tile_origin(tiles, x, y, grid_w, grid_h) for _, x, y in ignore_tiles]
    images, rows = [], []
    seen = set()
    tile_stats = []
    for split, col, row in plan:
        filename = tiles[col, row][0]
        px, py = tile_origin(tiles, col, row, grid_w, grid_h)
        img = cv2.imread(str(raw / "tiles" / filename), cv2.IMREAD_GRAYSCALE)
        if img is None:
            raise OSError(f"Cannot read tile {filename}")
        height, width = img.shape
        # Reject any placement touching a tile boundary. The 60 chosen tiles
        # are at least two columns or five rows apart and share no SEM pixels.
        a, b, c, d = extent.T
        selected = ((a >= px + 1) & (b >= py + 1) &
                    (c <= px + width - 1) & (d <= py + height - 1))
        for ex, ey in excluded_regions:
            if abs(ex - px) < width and abs(ey - py) < height:
                # The supplementary tiles may be near a primary tile.
                # Remove every crop meeting it, with a 10 px safety margin.
                selected &= ((c < ex - 10) | (a > ex + width + 10) |
                             (d < ey - 10) | (b > ey + height + 10))
        indices = np.flatnonzero(selected)
        known_idx = None
        if author_labels is not None:
            reported_type, local_id = author_labels[col, row]
            # DAFT v2 uses 0-based GDS traversal order. The completeness rules
            # round location and size separately. Cells are enumerated before
            # any image-dependent correction against power lines is applied.
            rx, ry = np.rint(a - px), np.rint(b - py)
            sx, sy = np.rint(c - a), np.rint(d - b)
            complete = np.flatnonzero((rx >= 0) & (ry >= 0) &
                                      (rx + sx <= width) & (ry + sy <= height))
            known_idx = complete[local_id]
            if names[known_idx] != reported_type or known_idx not in indices:
                raise ValueError(f"Unmatched DAFT positive in {filename}")
        if seen.intersection(indices):
            raise ValueError("A physical placement appears in more than one tile")
        seen.update(indices)
        for idx in indices:
            x0, y0, x1, y1 = np.rint(extent[idx] - [px, py, px, py]).astype(int)
            # Bounds in the published 90 nm GDS overlap adjacent placement
            # rows; use the central 80% of the cross-row extent for imaging.
            trim = round((x1 - x0) * 0.10)
            x0, x1 = x0 + trim, x1 - trim
            if (x1 <= x0) or (y1 <= y0):
                raise ValueError(f"Empty crop: {idx}")
            crop = img[y0:y1, x0:x1].T
            if angles[idx] == 180:
                crop = crop[::-1, ::-1]
            if reflected[idx]:
                crop = crop[::-1, :]
            normalized = cv2.resize(crop, (64, 32), interpolation=cv2.INTER_AREA)
            (gx, gy), (gx1, gy1) = boxes[idx]
            orientation = ("MX" if reflected[idx] else "R0") if angles[idx] == 0 else (
                "MY" if reflected[idx] else "R180")
            rows.append((len(rows), f"90-{idx:06d}", names[idx], split, filename,
                         round(gx1 - gx, 3), round(gy1 - gy, 3), orientation,
                         col, row, x0, y0, x1, y1, round(gx, 3), round(gy, 3),
                         round(origins[idx, 0], 3), round(origins[idx, 1], 3),
                         int(angles[idx]), int(reflected[idx])))
            if author_labels is not None:
                rows[-1] += (int(idx == known_idx), local_id if idx == known_idx else "")
            images.append(normalized)
        tile_stats.append({"filename": filename, "split": split, "grid_x": col,
                           "grid_y": row, "corrected_global_x": px, "global_y": py,
                           "placements": len(indices)})
    header = ("row_id cell_id cell_type split tile width_um height_um orientation "
              "grid_x grid_y x0 y0 x1 y1 gds_x_um gds_y_um "
              "origin_x_um origin_y_um rotation_deg x_reflection").split()
    if author_labels is not None:
        header += ["is_known_functional_change", "daft_index"]
    with tempfile.TemporaryDirectory(dir=data_dir) as work:
        temp = Path(work)
        np.savez_compressed(temp / "cells.npz", images=np.stack(images))
        with (temp / "cells.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(header)
            writer.writerows(rows)
        (temp / "tiles.json").write_text(json.dumps(tile_stats, indent=2) + "\n")
        for filename in ["cells.csv", "cells.npz", "tiles.json"]:
            (temp / filename).replace(data_dir / (prefix + filename))
    print(f"Prepared {len(rows)} unique placements from {len(plan)} tiles.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--download-only", action="store_true")
    args = parser.parse_args()
    raw = args.data_dir / "raw"
    (raw / "tiles").mkdir(parents=True, exist_ok=True)
    tiles = read_small_archives(raw)
    entries = read_directory(raw)
    plan = tile_plan()
    selected = [entries["90nm/tiles/" + tiles[x, y][0]] for _, x, y in plan]
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        list(pool.map(lambda entry: retrieve_tile(raw, entry), selected))
    if not args.download_only:
        build_crops(args.data_dir, tiles, plan)


if __name__ == "__main__":
    main()
