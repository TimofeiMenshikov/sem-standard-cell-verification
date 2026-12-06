# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = ["numpy==1.23.0", "gdspy==1.6.11", "imutils==0.5.4", "opencv-python-headless==4.6.0.66"]
# ///
"""Run native ChipSuite on all imaged GDS placements. Cache the original Hough detections.

Use the published run_90nm.py configuration and enumeration order (start at 10,10).
After preparing the full SEM data, run `uv run --script scripts/full_chipsuite.py`.
Only the HTML, debug images, and the optional identification of already flagged cells
are omitted. The true-position lists are used by the report, never by the algorithm.
"""

import argparse
import ast
import contextlib
import csv
import functools
import os
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw"
CACHE = ROOT / "tmp/full_baseline"
OUTPUT = ROOT / "results/full_chip"
SOURCE = RAW / "ChipSuite"
COMMIT = "323f2b565e3bc168e266d7593d0f3fc6f6990afe"
EDGES = [[23118, 27288], [141220, 27474], [141051, 145519], [22950, 145322]]


def note(*args):
    print(*args, file=sys.stderr, flush=True)


def upstream():
    if not SOURCE.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--quiet",
                "https://github.com/emsec/ChipSuite.git",
                str(SOURCE),
            ],
            check=True,
        )
        subprocess.run(
            ["git", "-C", str(SOURCE), "checkout", "--quiet", COMMIT], check=True
        )
    if (
        subprocess.check_output(
            ["git", "-C", str(SOURCE), "rev-parse", "HEAD"], text=True
        ).strip()
        != COMMIT
    ):
        raise ValueError("Unexpected ChipSuite revision")
    subprocess.run(
        [
            "git",
            "-C",
            str(SOURCE),
            "diff",
            "--quiet",
            "HEAD",
            "--",
            "chipsuite",
            "run_90nm.py",
        ],
        check=True,
    )
    sys.path.insert(0, str(SOURCE))
    cv2.setNumThreads(1)
    from chipsuite import cvhelper

    # All callers treat these immutable gradients as read-only templates.
    cvhelper.ball_template = functools.lru_cache(maxsize=1024)(cvhelper.ball_template)


def read_settings():
    parsed = ast.parse((SOURCE / "run_90nm.py").read_text())
    result = {}
    for node in ast.walk(parsed):
        if isinstance(node, ast.If) and ast.unparse(node.test) in (
            "ALGORITHM == 2",
            "ALGORITHM == 3",
        ):
            kind = "fill" if ast.unparse(node.test).endswith("2") else "std"
            result[kind] = {}
            for stmt in node.body:
                c = stmt.value if isinstance(stmt, ast.Expr) else None
                if isinstance(c, ast.Call) and isinstance(c.func, ast.Attribute):
                    name = c.func.attr
                    if name.startswith("set_") and name not in (
                        "set_cell_identifier",
                        "set_html_output",
                    ):
                        result[kind][name] = [ast.literal_eval(a) for a in c.args]
    return result


def geometry():
    from chipsuite import Algorithm3, GDSLoader

    path = CACHE / "geometry.npz"
    if not path.exists():
        loader = GDSLoader()
        loader.load_gds(str(RAW / "90nm.gds"), EDGES, "R90", False)
        bbs = loader.bboxes
        tokens = [Algorithm3.posinv_name(b[2]) for b in bbs]
        keys, inv = np.unique(tokens, return_inverse=True)
        is_fill = np.array([b[1] for b in bbs], dtype=bool)
        known = {
            int(r["cell_id"][3:]): r
            for r in csv.DictReader((ROOT / "data/confirmed_cases.csv").open())
        }
        for i, row in known.items():
            assert bbs[i][2].split('"')[1] == row["expected_gds_type"]
        assert len(bbs) == 453850, (len(bbs), int(is_fill.sum()))
        np.savez_compressed(
            path,
            extent=np.array([b[4] for b in bbs]),
            key=inv.astype(np.int16),
            keys=keys,
            fill=is_fill,
        )
        del loader, bbs, tokens
    with np.load(path) as a:
        return {key: a[key] for key in a}


def grid():
    from chipsuite import StitchingInfo

    st = StitchingInfo()
    name = CACHE / "mist.txt"
    with zipfile.ZipFile(RAW / "stitching.zip") as archive:
        name.write_bytes(archive.read("90nm/img-global-positions-0.txt"))
    st.load_mist_file(str(name))
    st.set_image_folder(str(RAW / "tiles"))
    st.pw = st.ph = 4096
    st.t_width = max(p[0] for p in st.stitching) + 1
    st.t_height = max(p[1] for p in st.stitching) + 1
    return st


def inventory(geo, st):
    from chipsuite import BboxGenerator

    b = BboxGenerator([], st)
    b.set_corr_x(
        lambda x, y, px: round(
            px - (st.t_width - x) * y * 170 / (st.t_width * st.t_height)
        )
    )
    a, d, e, f = geo["extent"].T
    plan = {}
    for (x, y), element in st.stitching.items():
        px, py = b.correct_stitching(element)
        idx = np.flatnonzero(
            (e >= px) & (f >= py) & (a < px + st.pw) & (d < py + st.ph)
        )
        if len(idx):
            xywh = np.rint(
                np.column_stack(
                    (a[idx] - px, d[idx] - py, e[idx] - a[idx], f[idx] - d[idx])
                )
            ).astype(np.int32)
            plan[x, y] = (element["file"], idx, xywh)
    return plan


def bounds(geom):
    # Algorithm.cut_tile_edges, evaluated on exactly the same bbox set.
    xy, wh = geom[:, :2], geom[:, 2:]
    return np.concatenate(
        (np.maximum(0, xy.min(axis=0)), np.minimum(4095, (xy + wh).max(axis=0)))
    )


def hough_path(x, y):
    return CACHE / f"hough/{x}_{y}.npz"


def measure(geo, pos, item):
    from chipsuite import PowerLineDetector2, PowerLineDetector

    x, y = pos
    p = hough_path(x, y)
    name, ids, geom = item
    img = cv2.imread(str(RAW / "tiles" / name), cv2.IMREAD_GRAYSCALE)
    assert img is not None and img.shape == (4096, 4096), name
    saved = {}
    by_bounds = {}
    for kind in ("std", "fill"):
        boxes = geom if kind == "std" else geom[geo["fill"][ids]]
        if not len(boxes):
            continue
        x0, y0, x1, y1 = bounds(boxes)
        roi = img[y0:y1, x0:x1]
        if not roi.size:
            continue
        box = (x0, y0, x1, y1)
        if box not in by_bounds:
            if pos == (10, 10):
                d = PowerLineDetector2()
                d.set_values(2, 1, 120, 0.9, 0.8)
                d.detect_powerlines(roi)
                if d.direction != PowerLineDetector.DIR_Y:
                    raise ValueError(
                        "Unexpected power-line orientation on published start tile"
                    )
            lines, _ = PowerLineDetector2.hough_edges(
                roi, PowerLineDetector.DIR_Y, 1, True, 120, 0.8
            )
            by_bounds[box] = np.empty((0, 1, 2), np.float32) if lines is None else lines
        saved[kind] = by_bounds[box]
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix(".tmp.npz")
    np.savez_compressed(temp, **saved)
    temp.replace(p)


def collect(geo, plan, workers, watch):
    pending = {pos for pos in plan if not hough_path(*pos).exists()}
    note(
        "Tile geometry covers",
        len(plan),
        "fields;",
        len(pending),
        "fields need Hough data",
    )
    with ThreadPoolExecutor(workers) as pool:
        while pending:
            ready = [
                pos
                for pos in sorted(pending)
                if (RAW / "tiles" / plan[pos][0]).exists()
            ]
            for _ in pool.map(lambda pos: measure(geo, pos, plan[pos]), ready):
                pass
            pending.difference_update(ready)
            if ready:
                note("Hough complete", len(plan) - len(pending), "/", len(plan))
            if pending and not ready:
                if not watch:
                    break
                time.sleep(3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=["all", "hough", "score", "report", "pilot", "prefix", "audit"],
        default="all",
    )
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--watch", action="store_true")
    parser.add_argument(
        "--start-field",
        type=int,
        default=0,
        help="First field in published scan order to score",
    )
    parser.add_argument(
        "--end-field", type=int, help="Exclusive end of a scoring shard"
    )
    args = parser.parse_args()
    CACHE.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    upstream()
    geo = geometry()
    st = grid()
    plan = inventory(geo, st)
    if args.stage in ("all", "hough"):
        collect(geo, plan, args.workers, args.watch)
    if args.stage in ("all", "score", "pilot", "prefix"):
        if args.stage in ("all", "score") and any(
            not hough_path(*pos).exists() for pos in plan
        ):
            raise FileNotFoundError(
                "Some SEM fields have not yet been prepared. Supply all TIFFs, or use --stage all --watch while downloading."
            )
        from full_chipsuite_score import run_score

        run_score(
            geo,
            st,
            plan,
            args.workers,
            args.stage == "pilot",
            args.stage == "prefix",
            args.start_field,
            args.end_field,
        )
    if args.stage in ("all", "audit"):
        from full_chipsuite_score import audit

        audit(geo, st, plan, args.workers)
    if args.stage in ("all", "report"):
        from full_chipsuite_score import report

        report(geo, plan)


if __name__ == "__main__":
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        main()
