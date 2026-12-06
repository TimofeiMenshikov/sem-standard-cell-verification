"""Verify the published 90 nm positive cases by exact SEM pixel equality."""
import argparse
import ast
import csv
import hashlib
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import pymupdf

from prepare_data import DATA
from prepare_external import AUTHOR_LABELS


NOTEBOOK_URL = "https://zenodo.org/records/19565490/files/run.ipynb?download=1"
# Stable mirror of the authors' 2024-01-14 version of ePrint 2022/1720.
PDF_URL = "https://opencryptology.org/2022/1720/versions/20240114T061334Z.pdf"
PAPER_URL = "https://eprint.iacr.org/2022/1720"
NOTEBOOK_SHA = "ea1fdeb51e2bc4df68dea1ebe23061a3816ad4bc20b31b56ac9c15ef831f7fa1"
PDF_SHA = "50fbe8635444998ef06f6261b643d4fb33bb1e3a8f59c822a2c33cf8dddf8b64"
# Page 17 of this PDF stores the upper (observed) images as lossless rasters.
# Object references are stable for the pinned SHA256. PDF rotation is a
# display transform only; the encoded grayscale samples have the TIFF axes.
FUNCTIONAL_PANELS = {106: 1, 108: 2, 110: 3, 112: 4, 114: 5, 116: 6}
FILLER_XREF = 98
DEMO_TILE = "Tile_011-030-000000_0-000.s0001_e00.tif"


def source_file(raw, name, url, checksum):
    file = raw / name
    if not file.exists():
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req, timeout=100) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != checksum:
            raise ValueError(f"Unexpected download for {name}")
        file.write_bytes(payload)
    if hashlib.sha256(file.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Unexpected source version: {name}")
    return file


def verify_authors_notebook(path):
    notebook = json.loads(path.read_text())
    for cell in notebook["cells"]:
        code = "".join(cell.get("source", []))
        if "true_positives = {" not in code:
            continue
        tree = ast.parse(code)
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id == "true_positives":
                    identifiers = ast.literal_eval(node.value)[90]
                    expected = {f"{t}_Tile_{y+1:03d}-{x+1:03d}-000000_0-000.s0001_e00.tif_{i}"
                                for (x, y), (t, i) in AUTHOR_LABELS.items()}
                    if set(identifiers) == expected and len(identifiers) == 6:
                        return
    raise ValueError("DAFT's 90 nm verification list disagrees with the manifest")


def raster(doc, xref):
    data = doc.extract_image(xref)["image"]
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)


def exact_location(image, query):
    if any(v < q for v, q in zip(image.shape, query.shape)):
        return None
    corr = cv2.matchTemplate(image, query, cv2.TM_CCOEFF_NORMED)
    _, _, _, (x, y) = cv2.minMaxLoc(corr)
    if np.array_equal(query, image[y:y + query.shape[0], x:x + query.shape[1]]):
        return x, y
    return None


def result_row(row, kind, panel, observed, x, y):
    return {
        "cell_id": row["cell_id"], "expected_gds_type": row["cell_type"],
        "split": row["split"], "tile": row["tile"], "change_kind": kind,
        "origin_x_um": row["origin_x_um"], "origin_y_um": row["origin_y_um"],
        "daft_index": row.get("daft_index", ""), "appendix_panel": panel,
        "paper_patch_x": x, "paper_patch_y": y,
        "paper_patch_width": observed.shape[1], "paper_patch_height": observed.shape[0],
        "max_pixel_error": 0, "source_paper": PAPER_URL,
        "source_daft": "https://doi.org/10.5281/zenodo.19565490" if kind == "functional" else "",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    args = parser.parse_args()
    directory = args.data_dir
    raw = directory / "raw"
    notebook = source_file(raw, "daft-v2-run.ipynb", NOTEBOOK_URL, NOTEBOOK_SHA)
    pdf = source_file(raw, "puschner-preprint.pdf", PDF_URL, PDF_SHA)
    verify_authors_notebook(notebook)
    with (directory / "external_cells.csv").open() as stream:
        known = [r for r in csv.DictReader(stream) if r["is_known_functional_change"] == "1"]
    if len(known) != 6:
        raise ValueError("Expected six functional replacements")
    results = []
    with pymupdf.open(pdf) as doc:
        queries = {n: raster(doc, n) for n in FUNCTIONAL_PANELS}
        for row in known:
            tile = cv2.imread(str(raw / "tiles" / row["tile"]), cv2.IMREAD_GRAYSCALE)
            x0, y0 = max(0, int(row["x0"]) - 100), max(0, int(row["y0"]) - 100)
            roi = tile[y0:int(row["y1"]) + 100, x0:int(row["x1"]) + 100]
            matches = []
            for n, observed in queries.items():
                loc = exact_location(roi, observed)
                if loc:
                    x, y = loc
                    matches.append(result_row(row, "functional", FUNCTIONAL_PANELS[n],
                                              observed, x0 + x, y0 + y))
            if len(matches) != 1:
                raise ValueError(f"Paper does not uniquely confirm {row['cell_id']}")
            results.extend(matches)
        if len({r["appendix_panel"] for r in results}) != 6:
            raise ValueError("A published panel was used twice")
        observed = raster(doc, FILLER_XREF)
        tile = cv2.imread(str(raw / "tiles" / DEMO_TILE), cv2.IMREAD_GRAYSCALE)
        loc = exact_location(tile, observed)
        if loc is None:
            raise ValueError("Paper filler cutout does not match the demo tile")
        x, y = loc
        cx, cy = x + observed.shape[1] / 2, y + observed.shape[0] / 2
        with (directory / "cells.csv").open() as stream:
            containing = [r for r in csv.DictReader(stream) if r["tile"] == DEMO_TILE and
                          int(r["x0"]) <= cx < int(r["x1"]) and int(r["y0"]) <= cy < int(r["y1"])]
        if len(containing) != 1 or not containing[0]["cell_type"].startswith("FILL_"):
            raise ValueError("Ambiguous GDS match for the filler replacement")
        results.append(result_row(containing[0], "filler", 1, observed, x, y))
    path = directory / "confirmed_cases.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)
    print(f"Verified {len(results)} independent GDS-to-SEM discrepancies by exact pixel equality.")


if __name__ == "__main__":
    main()
