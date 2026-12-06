# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = ["numpy==1.23.0", "gdspy==1.6.11", "imutils==0.5.4", "opencv-python-headless==4.6.0.66"]
# ///
"""Replay the authors' 90 nm filler demo. Run: uv run --script scripts/chipsuite_demo.py"""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import sys
import tempfile
from importlib.metadata import version
from unittest.mock import patch


COMMIT = "323f2b565e3bc168e266d7593d0f3fc6f6990afe"
SOURCE = "https://github.com/emsec/ChipSuite"
ROOT = Path(__file__).resolve().parents[1]


def replay(source, output, work, paper=None):
    # Relative paths in run_90nm_demo.py resolve against this scratch directory.
    (work / "data").symlink_to(source / "data", target_is_directory=True)
    (work / "output").symlink_to(output, target_is_directory=True)
    script = source / "run_90nm_demo.py"
    sys.path.insert(0, str(source))
    import chipsuite

    checks = []
    original = chipsuite.Algorithm2.analyze_bbox

    def record(self, crop, identifier):
        flagged, images = original(self, crop, identifier)
        checks.append((identifier, bool(flagged)))
        return flagged, images

    previous = Path.cwd()
    try:
        os.chdir(work)
        with patch.object(chipsuite.Algorithm2, "analyze_bbox", record), patch.object(
            chipsuite.BboxGenerator, "show_boxes", lambda *args: None
        ), patch.object(sys, "argv", [str(script), "fill"]):
            run = runpy.run_path(str(script), run_name="__main__")
    finally:
        os.chdir(previous)
        sys.path.remove(str(source))

    algo = run["algorithm"]
    if algo.asked_count != sum(flagged for _, flagged in checks) or algo.tile_count != 1:
        raise ValueError("Upstream summary and per-cell results disagree.")
    boxes = {
        identifier: (i, bbox)
        for i, (bbox, _, identifier, _, _) in enumerate(run["gdsloader"].bboxes)
    }
    rows = []
    for identifier, flagged in checks:
        i, bounds = boxes[identifier]
        (gx, gy), (gx1, gy1) = bounds
        rows.append({
            "cell_id": f"90-{i:06d}", "gds_x_um": round(gx, 3), "gds_y_um": round(gy, 3),
            "gds_x1_um": round(gx1, 3), "gds_y1_um": round(gy1, 3),
            "candidate": int(flagged), "gds_reference": identifier,
        })
    with (output / "all_checks.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

    html = (output / algo.html_filename).read_text(encoding="utf-8")
    candidates = [row for row in rows if row["candidate"]]
    blocks = re.findall(r"<h2>Candidate ([\d_]+)</h2>(.+?)</table>", html, re.DOTALL)
    if len(blocks) != len(candidates):
        raise ValueError("Incomplete HTML result from ChipSuite.")
    fields = ["candidate_id", "tile_x_px", "tile_y_px", "vias", *rows[0]]
    with (output / "candidates.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row, (candidate_id, block) in zip(candidates, blocks):
            if row["gds_reference"] not in block:
                raise ValueError("Candidate order differs from upstream HTML.")
            point = re.search(r"X,Y,W,H:</td><td>(-?\d+) (-?\d+)", block)
            vias = re.search(r"Vias: (\d+)", block)
            writer.writerow(dict(row, candidate_id=candidate_id, tile_x_px=point[1],
                                 tile_y_px=point[2], vias=vias[1]))
    stitch = run["stitching_info"]
    tile = stitch.stitching[29, 10]["file"]
    inputs = source / "data" / "90nm_demo"
    settings = ("filler_optimal_repeat", "filler_score_threshold", "blur_value_x", "blur_value_y",
                "blur_halved", "adaptive_gaussian_threshold", "adaptive_gaussian_const",
                "erode_iter", "dilate_iter", "min_via_radius", "max_via_radius",
                "min_variance", "min_correlation", "num_vias", "cx1", "cy1", "cx2", "cy2")
    summary = {
        "source": f"{SOURCE}/blob/{COMMIT}/run_90nm_demo.py", "mode": "fill",
        "algorithm": type(algo).__name__, "tile": tile, "grid_xy": [29, 10],
        "pixels_wh": [stitch.pw, stitch.ph], "checked_fillers": len(checks),
        "flagged_candidates": len(candidates), "ground_truth_used_by_detector": False,
        "image_edges": run["IMAGE_EDGES"], "gds_transform": "R90",
        "settings": {key: getattr(algo, key) for key in settings},
        "python": sys.version.split()[0], "dependencies": {
            key: version(key) for key in ["numpy", "gdspy", "imutils", "opencv-python-headless"]
        },
        "input_sha256": {str(path.relative_to(inputs)): hashlib.sha256(path.read_bytes()).hexdigest()
                         for path in [inputs / "90nm.gds", inputs / "img-global-positions-0.txt",
                                      inputs / "tiles" / tile]},
        "headless_changes": "Skip final interactive box overlay. Record original per-cell decisions.",
    }
    if paper:
        import cv2
        import numpy as np

        paper_sha = hashlib.sha256(paper.read_bytes()).hexdigest()
        if paper_sha != "50fbe8635444998ef06f6261b643d4fb33bb1e3a8f59c822a2c33cf8dddf8b64":
            raise ValueError("Expected the pinned ePrint 2022/1720 PDF.")
        subprocess.run(["pdfimages", "-f", "17", "-l", "17", "-png",
                        str(paper), str(work / "panel")], check=True)
        published = cv2.imread(str(work / "panel-000.png"), cv2.IMREAD_GRAYSCALE)
        if len(blocks) != 1 or published is None:
            raise ValueError("Expected one candidate and the first appendix panel.")
        candidate, = candidates
        candidate_id, _ = blocks[0]
        cutout = output / f"{algo.html_filename}_images" / f"{candidate_id}_0.png"
        detected = cv2.imread(str(cutout), cv2.IMREAD_GRAYSCALE)
        if not np.array_equal(detected, published):
            raise ValueError("Detected crop differs from the published filler replacement.")
        summary["paper_confirmation"] = {
            "source": "https://eprint.iacr.org/2022/1720", "pdf_sha256": paper_sha,
            "location": "Appendix A.1, p. 17, first observed filler replacement, PDF object 98",
            "candidate_id": candidate_id, "cell_id": candidate["cell_id"],
            "identical_pixels": int(published.size), "max_pixel_error": 0,
            "row_major_uint8_sha256": hashlib.sha256(published.tobytes()).hexdigest(),
        }
    (output / "run.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="existing checkout of the pinned ChipSuite commit")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "chipsuite_demo")
    parser.add_argument("--paper", type=Path, help="verify the output against the authors' PDF with pdfimages")
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as scratch:
        work = Path(scratch)
        source = args.source.resolve() if args.source else work / "ChipSuite"
        if not args.source:
            subprocess.run(["git", "init", "-q", str(source)], check=True)
            subprocess.run(["git", "-C", str(source), "fetch", "--depth", "1",
                            SOURCE + ".git", COMMIT], check=True)
            subprocess.run(["git", "-C", str(source), "checkout", "-q", "--detach", COMMIT], check=True)
        head = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
        if head != COMMIT:
            raise SystemExit(f"Expected ChipSuite commit {COMMIT}, found {head}.")
        subprocess.run(["git", "-C", str(source), "diff", "--quiet", "HEAD", "--",
                        "run_90nm_demo.py", "chipsuite", "data/90nm_demo"], check=True)
        replay(source, output, work, args.paper.resolve() if args.paper else None)
