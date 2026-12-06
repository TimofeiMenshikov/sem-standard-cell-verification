# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = ["numpy==1.23.0", "gdspy==1.6.11", "imutils==0.5.4", "opencv-python-headless==4.6.0.66"]
# ///
"""Measure how image resolution affects the fixed via detector for one confirmed mismatch."""

import argparse
import contextlib
import csv
import gzip
import hashlib
import json
import os
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from full_chipsuite import (
    COMMIT,
    RAW,
    ROOT,
    geometry,
    grid,
    hough_path,
    inventory,
    read_settings,
    upstream,
)
from full_chipsuite_score import native_algorithm, rois

TARGET = 330522
NATIVE_LEVELS = "native", "half", "32x64"
LEVELS = *NATIVE_LEVELS, "gds_native", "gds_saved_32x64"

# SHA256 of the row-major grayscale pixels decoded by verify_cases.raster from
# Appendix A.1, pair 3, in the preprint pinned in scripts/verify_cases.py.
PUBLISHED_RASTERS = {
    "observed": (
        110,
        "3526072e7bb9c650f30e43d90b21357c3bd43820eab7059e2d977d9aab1e2c62",
    ),
    "online": (111, "1bf8eb3691d5ccc30f855fab45c71259dc5213e2c34743bebe450b87a2eff916"),
}


def by_gds_id(name):
    return int(name.split("-")[1])


def crop_inventory():
    """Recover the exact chosen native ROI, including the stateful power-line filtering."""
    upstream()
    geo = geometry()
    stitching = grid()
    plan = inventory(geo, stitching)
    if not all(hough_path(*pos).is_file() for pos in plan):
        raise SystemExit(
            "Run 'uv run --script scripts/full_chipsuite.py --stage hough' first."
        )
    with np.load(
        ROOT / "results/full_chip/baseline_flags.npz", allow_pickle=False
    ) as archive:
        native = {
            key: archive[key]
            for key in ["frozen_alarm", "online_alarm", "tile_names", "observed_tile"]
        }
    indices = []
    with gzip.open(ROOT / "data/full_chip/cells.csv.gz", "rt") as source:
        for record in csv.DictReader(source):
            index = int(record["row_id"])
            if (
                record["cell_type"] == "UO"
                and record["orientation"] == "R180"
                and record["fresh"] == "1"
            ):
                if np.isfinite(native["frozen_alarm"][index]) and np.isfinite(
                    native["online_alarm"][index]
                ):
                    indices.append(index)
    wanted = {i: str(native["tile_names"][native["observed_tile"][i]]) for i in indices}
    with (ROOT / "results/full_chip/baseline_references.csv").open() as source:
        refs = {
            r["policy"]: (by_gds_id(r["cell_id"]), r["tile"])
            for r in csv.DictReader(source)
            if r["orientation_key"] == geo["keys"][geo["key"][TARGET]]
        }
    for ref, tile in refs.values():
        wanted[ref] = tile
    selections = defaultdict(set)
    for i, tile in wanted.items():
        selections[tile].add(i)
    locs = rois(geo, stitching, plan, partial=True)
    pixels, coordinates = {}, {}
    for pos, items in locs.items():
        name = plan[pos][0]
        if name not in selections:
            continue
        img = cv2.imread(str(RAW / "tiles" / name), cv2.IMREAD_GRAYSCALE)
        for i, x, y, x1, y1 in items.get("std", []):
            i = int(i)
            if i in selections[name]:
                pixels[i] = img[y:y1, x:x1].copy()
                coordinates[i] = [name, int(x), int(y), int(x1), int(y1)]
    if not np.all(np.isin(list(wanted), list(pixels))):
        raise ValueError("A designated native ROI is missing.")
    return indices, pixels, coordinates, refs, native


def degrade(image, level):
    """Same native field of view, interpolation coordinates, orientation and detector window."""
    h, w = image.shape
    if level == "native":
        return image
    size = (int(round(w / 2)), int(round(h / 2))) if level == "half" else (32, 64)
    compressed = cv2.resize(image, size, interpolation=cv2.INTER_AREA)
    return cv2.resize(compressed, (w, h), interpolation=cv2.INTER_LINEAR)


def project_sources(ids):
    """Reconstruct the exact raw GDS crop and read its actual uint8 input to the network."""
    data = ROOT / "data/full_chip"
    saved = np.load(data / "images.npy", mmap_mode="r")
    by_tile = defaultdict(list)
    with gzip.open(data / "cells.csv.gz", "rt") as source:
        for r in csv.DictReader(source):
            i = int(r["row_id"])
            if i in ids:
                if r["orientation"] != "R180" or r["mosaic_crop"] != "0":
                    raise ValueError(
                        f"GDS-ROI protocol needs a single complete R180 view for {i}"
                    )
                box = [int(r[k]) for k in ["x0", "y0", "x1", "y1"]]
                by_tile[r["tile"]].append((i, box))
    result = {}
    for tile, chosen in by_tile.items():
        image = cv2.imread(str(RAW / "tiles" / tile), cv2.IMREAD_GRAYSCALE)
        for i, (x0, y0, x1, y1) in chosen:
            crop = image[y0:y1, x0:x1].copy()
            check = cv2.resize(
                crop.T[::-1, ::-1], (64, 32), interpolation=cv2.INTER_AREA
            )
            if not np.array_equal(check, saved[i]):
                raise ValueError(
                    f"Native GDS crop does not regenerate the neural input for {i}."
                )
            reconstructed = cv2.resize(
                saved[i][::-1, ::-1].T.copy(),
                (x1 - x0, y1 - y0),
                interpolation=cv2.INTER_LINEAR,
            )
            result[i] = {"gds_native": crop, "gds_saved_32x64": reconstructed}
    return result


def representation(algorithm, image):
    _, _, centers = algorithm.via_images(image)
    _, mask = algorithm.generate_via_mask(image)
    return image, mask, np.array(centers, dtype=float).reshape(-1, 2)


def best_error(alg, query, ref, preprocess):
    return min(
        float(val) for val, _ in alg.sweep_correlate(query, ref, preprocess, True)
    )


def register_centers(query, ref):
    """Translate a reference without rotation or deformation; retain only bijective pairings."""
    if len(query) == 0 or len(query) != len(ref):
        return None
    diff = query[:, None, :] - ref[None, :, :]
    trials = diff.reshape(-1, 2)
    errors = np.linalg.norm(
        diff[None, :, :, :] - trials[:, None, None, :], axis=-1
    ).min(-1)
    # Median nearest distance gives a robust starting shift; use clipped residual and then
    # minimum translation for a deterministic tiebreak. Distances are in native pixels.
    rank = np.lexsort(
        (
            np.linalg.norm(trials, axis=1),
            np.minimum(errors, 5).sum(1),
            np.median(errors, axis=1),
        )
    )
    distances = np.linalg.norm(diff - trials[rank[0]], axis=-1)
    paired = distances.argmin(1)
    if len(np.unique(paired)) != len(ref):
        return None
    shift = np.median(query - ref[paired], axis=0)
    distances = np.linalg.norm(diff - shift, axis=-1)
    if not np.array_equal(distances.argmin(1), paired):
        return None
    return shift, paired, distances[np.arange(len(query)), paired]


def describe_alignment(panels, coords):
    """Map matched positions onto the actual model input for scale and field-of-view checks."""
    with gzip.open(ROOT / "data/full_chip/cells.csv.gz", "rt") as source:
        row = next(r for r in csv.DictReader(source) if int(r["row_id"]) == TARGET)
    tile, tx, ty, _, _ = coords[TARGET]
    if row["tile"] != tile or row["orientation"] != "R180":
        raise ValueError(
            "This coordinate transform is specific to the measured R180 cell."
        )
    x0, y0, x1, y1 = (int(row[k]) for k in ["x0", "y0", "x1", "y1"])

    def neural_xy(point):
        x, y = point + [tx - x0, ty - y0]
        # Resize works on pixel-center coordinates. The actual input is transposed
        # and rotated by 180 degrees before OpenCV area resizing.
        return np.array(
            [63.5 - (y + 0.5) * 64 / (y1 - y0), 31.5 - (x + 0.5) * 32 / (x1 - x0)]
        )

    result = {
        "observed_native_tile": tile,
        "observed_neural_roi_xyxy": [x0, y0, x1, y1],
        "mapping": "reference xy + translation -> observed xy in native pixel-center coordinates. The transform describes the centers and is separate from ChipSuite's sliding-window score.",
        "banks": {},
    }
    for bank in ["frozen", "online"]:
        q = panels["observed_native_centers"]
        r = panels[bank + "_native_centers"]
        registered = register_centers(q, r)
        if registered is None:
            raise ValueError("The case and reference centers did not pair one-to-one.")
        shift, assignments, distances = registered
        records = []
        for i, j in enumerate(assignments):
            point = r[j] + shift
            q_neural, r_neural = neural_xy(q[i]), neural_xy(point)
            records.append(
                dict(
                    observed_index=i,
                    reference_index=int(j),
                    observed_xy=q[i].tolist(),
                    aligned_reference_xy=point.tolist(),
                    distance_native_px=float(distances[i]),
                    observed_neural_xy=q_neural.tolist(),
                    aligned_reference_neural_xy=r_neural.tolist(),
                    distance_neural_px=float(np.linalg.norm(q_neural - r_neural)),
                )
            )
        result["banks"][bank] = dict(
            reference_to_observed_xy=shift.tolist(),
            matches=sorted(records, key=lambda item: -item["distance_native_px"]),
        )
    return result


def write_csv(filename, records):
    with filename.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)


def verify_published_pair(panels, output):
    pair = {}
    for role, (xref, expected) in PUBLISHED_RASTERS.items():
        raw = panels[f"{role}_native_image"]
        digest = hashlib.sha256(raw.tobytes()).hexdigest()
        if digest != expected or raw.shape != (289, 186):
            raise ValueError(f"{role} does not match the published raster")
        pair[role] = dict(
            pdf_xref=xref, raw_uint8_sha256=digest, shape_hw=list(raw.shape)
        )
    result = dict(
        source="data/raw/puschner-preprint.pdf",
        pdf_sha256="50fbe8635444998ef06f6261b643d4fb33bb1e3a8f59c822a2c33cf8dddf8b64",
        page=17,
        appendix="A.1",
        pair=3,
        rasters=pair,
        note="The authors' lower reference image is the online reference. The frozen reference is an independent training example.",
    )
    (output / "resolution_published_pair.json").write_text(
        json.dumps(result, indent=2) + "\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--output", type=Path, default=ROOT / "results/uo_study")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        ids, pixels, box, refs, native = crop_inventory()
    print(f"{len(ids)} matched fresh positions, references {refs}", flush=True)
    settings = read_settings()
    alg = native_algorithm("std", settings)
    gds_sources = project_sources(set(pixels))

    def image_for(i, level):
        if level in NATIVE_LEVELS:
            return degrade(pixels[i], level)
        return gds_sources[i][level]

    ref_data = {}
    illustration = {}
    for bank, (i, _) in refs.items():
        for level in LEVELS:
            ref_data[bank, level] = representation(alg, image_for(i, level))
    for label, i in [
        ("observed", TARGET),
        *((key, value[0]) for key, value in refs.items()),
    ]:
        for level in LEVELS:
            img, mask, centers = representation(alg, image_for(i, level))
            illustration.update(
                {
                    f"{label}_{level}_image": img,
                    f"{label}_{level}_mask": mask,
                    f"{label}_{level}_centers": centers,
                }
            )
    np.savez_compressed(args.output / "resolution_panels.npz", **illustration)
    verify_published_pair(illustration, args.output)
    with (args.output / "resolution_alignment.json").open("w") as stream:
        json.dump(describe_alignment(illustration, box), stream, indent=2)
        stream.write("\n")

    def evaluate(i):
        worker = native_algorithm("std", settings)
        records = []
        for level in LEVELS:
            query, mask, centers = representation(worker, image_for(i, level))
            for bank, (ref_id, _) in refs.items():
                ref, refmask, refcenters = ref_data[bank, level]
                image_error = best_error(worker, query, ref, True)
                via_error = best_error(worker, mask, refmask, False)
                aligned = (
                    register_centers(centers, refcenters) if level == "native" else None
                )
                flag = (
                    image_error > settings["std"]["set_correlation_value"][0]
                    or via_error > settings["std"]["set_via_correlation_value"][0]
                )
                if level == "native" and flag != bool(native[bank + "_alarm"][i]):
                    raise AssertionError((i, bank, image_error, via_error))
                records.append(
                    dict(
                        cell_id=f"90-{i:06d}",
                        published_mismatch=int(i == TARGET),
                        template_policy=bank,
                        reference_id=f"90-{ref_id:06d}",
                        level=level,
                        n_vias=len(centers),
                        ref_n_vias=len(refcenters),
                        second_largest_native_distance=(
                            float(np.sort(aligned[2])[-2])
                            if aligned is not None and len(aligned[2]) >= 2
                            else None
                        ),
                        image_error=image_error,
                        via_error=via_error,
                        alarm=int(flag),
                    )
                )
        return records

    with ThreadPoolExecutor(args.workers) as executor:
        records = [r for result in executor.map(evaluate, ids) for r in result]
    write_csv(args.output / "resolution_per_cell.csv", records)
    summaries = []
    for bank in refs:
        for level in LEVELS:
            subset = [
                r
                for r in records
                if r["template_policy"] == bank and r["level"] == level
            ]
            (observed,) = [r for r in subset if r["published_mismatch"]]
            controls = [r for r in subset if not r["published_mismatch"]]
            summaries.append(
                dict(
                    template_policy=bank,
                    level=level,
                    positive_alarm=observed["alarm"],
                    positive_image_error=observed["image_error"],
                    positive_via_error=observed["via_error"],
                    positive_n_vias=observed["n_vias"],
                    reference_n_vias=observed["ref_n_vias"],
                    nominal=len(controls),
                    false_alarms=sum(r["alarm"] for r in controls),
                    controls_vias_median=float(
                        np.median([r["n_vias"] for r in controls])
                    ),
                    controls_zero_vias=sum(r["n_vias"] == 0 for r in controls),
                    controls_max_via_error=max(r["via_error"] for r in controls),
                )
            )
    write_csv(args.output / "resolution_summary.csv", summaries)
    case = dict(
        target="90-330522",
        native_roi_tiles={
            k: box[i]
            for k, i in [("observed", TARGET), *((k, v[0]) for k, v in refs.items())]
        },
        native_roi_note="TIFF x0,y0,x1,y1 in image orientation, prior to R180 normalization.",
        same_type="UO",
        same_orientation="R180",
        control_pool="All fresh nominal UO R180 scorable by both full-chip native baselines.",
        source_commit=COMMIT,
        opencv=cv2.__version__,
        levels=list(LEVELS),
        degradation="Same native crop and physical field of view for query and template. INTER_AREA downsampling in TIFF axes, followed by INTER_LINEAR restoration before unmodified detector. 32 columns x 64 rows in TIFF orientation corresponds to 32 rows x 64 columns after transpose.",
        gds_levels="gds_native uses the project's original (different) GDS crop. gds_saved_32x64 uses the exact input saved in images.npy, returned to native axes by reversing the common R180 and transpose, then enlarged with linear interpolation. Bit-identical regeneration from the original GDS crops is checked for every input.",
        scope="All five rows apply a fixed native image/mask detector. Original CNN is not retrained. The first three hold native ROI fixed. Last two hold project GDS ROI fixed.",
        reference_paper="https://eprint.iacr.org/2022/1720.pdf#page=17",
    )
    (args.output / "resolution_protocol.json").write_text(
        json.dumps(case, indent=2) + "\n"
    )
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
