"""Evaluate the original ChipSuite image and via stages on native 90 nm crops."""
import argparse
import ast
import contextlib
import copy
import json
import os
import re
import subprocess
import sys
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment import challenge, discrimination, operating, prepare, recall_threshold
from scripts.prepare_data import IMAGE_CORNERS

COMMIT = "323f2b565e3bc168e266d7593d0f3fc6f6990afe"
SOURCE = "https://github.com/emsec/ChipSuite.git"
IMAGE_THRESHOLD = 0.123
VIA_THRESHOLD = 0.006
ORIGIN = re.compile(r'^CellReference \("([^"]+)", at \(([^,]+), ([^)]+)\)')


def load_source(path):
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", SOURCE, str(path)], check=True)
        subprocess.run(["git", "-C", str(path), "checkout", "--quiet", COMMIT], check=True)
    actual = subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()
    if actual != COMMIT:
        raise ValueError(f"Expected ChipSuite revision {COMMIT}, found {actual}")
    sys.path.insert(0, str(path.resolve()))


def published_settings(source):
    """Read the functional-cell configuration directly from the pinned runner."""
    code = ast.parse((source / "run_90nm.py").read_text())
    branch, = [node for node in ast.walk(code) if isinstance(node, ast.If)
               and ast.unparse(node.test) == "ALGORITHM == 3"]
    calls = {}
    for statement in branch.body:
        if isinstance(statement, ast.Expr) and isinstance(statement.value, ast.Call):
            call = statement.value
            if isinstance(call.func, ast.Attribute) and call.func.attr != "set_cell_identifier":
                calls[call.func.attr] = [ast.literal_eval(x) for x in call.args]
    if calls["set_correlation_value"] != [IMAGE_THRESHOLD] or calls["set_via_correlation_value"] != [VIA_THRESHOLD]:
        raise ValueError("Upstream thresholds disagree with the normalized risk definition")
    return calls


def configure(raw, settings):
    from chipsuite import Algorithm3_4, BboxGenerator, GDSLoader, PowerLineDetector2, StitchingInfo

    gds = GDSLoader()
    gds.load_gds(str(raw / "90nm.gds"), IMAGE_CORNERS.astype(int).tolist(), "R90", False)
    stitching = StitchingInfo()
    stitching.set_image_folder(str(raw / "tiles"))
    with zipfile.ZipFile(raw / "stitching.zip") as archive, tempfile.TemporaryDirectory() as work:
        mist = archive.extract("90nm/img-global-positions-0.txt", work)
        stitching.load_mist_file(mist)
    # The authors take the tile dimensions from the first MIST entry. Move
    # one downloaded tile first while retaining the complete 2070-tile grid.
    first = next(key for key, entry in stitching.stitching.items()
                 if (raw / "tiles" / entry["file"]).is_file())
    stitching.stitching = {first: stitching.stitching[first], **stitching.stitching}
    stitching.parse_stitching_info()
    bboxes = BboxGenerator(gds.bboxes, stitching)
    w, h = stitching.t_width, stitching.t_height
    bboxes.set_corr_x(lambda x, y, px: round(px - (w - x) * y * 170 / (w * h)))
    power = PowerLineDetector2()
    power.set_values(2, 1, 120, 0.9, 0.8)
    alg = Algorithm3_4(bboxes, stitching, power)
    for name, values in settings.items():
        if name.startswith("set_") and name != "set_html_output":
            getattr(alg, name)(*values)
    alg.bboxes_on_edge = False
    alg.set_interactive_mode(False, 0)
    alg.prepare()
    return alg


def planned_pairs(rows, seed):
    classes, geometry, labels = prepare(rows)
    frames = []
    for split, extra_seed in [("val", 11), ("test", 17)]:
        take = (rows.split == split).to_numpy()
        if split == "val":
            take = take & (labels >= 0)
        subset = rows[take]
        indexes, alts = challenge(labels[take], geometry, classes, seed + extra_seed)
        pairs = subset.iloc[indexes].copy()
        pairs["counterfactual_type"] = [classes[a] for a in alts]
        pairs = pairs[~pairs.cell_type.str.contains("FILL", case=False)
                      & ~pairs.counterfactual_type.str.contains("FILL", case=False)]
        frames.append(pairs)
    return pd.concat(frames, ignore_index=True)


def native_crops(alg, metadata):
    from chipsuite import Algorithm

    refs = {}
    queries = {}
    for tile, batch in metadata.groupby("tile", sort=False):
        by_origin = {(r.cell_type, round(r.origin_x_um, 3), round(r.origin_y_um, 3)): r
                     for r in batch.itertuples()}
        def record(crop, identifier):
            match = ORIGIN.match(identifier)
            if match is None:
                raise ValueError(f"Unexpected upstream instance identifier {identifier}")
            name, x, y = match.groups()
            row = by_origin.get((name, round(float(x), 3), round(float(y), 3)))
            if row is not None:
                if row.split == "train":
                    key = alg.posinv_name(identifier)
                    if key not in refs:
                        refs[key] = (crop.copy(), row.cell_id)
                else:
                    queries[row.cell_id] = (crop.copy(), identifier)
            return False, None  # Capturing an input crop uses no GUI or HTML output.
        alg.analyze_bbox = record
        x, y = batch.iloc[0][["grid_x", "grid_y"]]
        alg.analyze_tile(int(x), int(y), Algorithm.MODE_ONLY_CELLS + 1)
    del alg.analyze_bbox
    return refs, queries


def alternate_id(identifier, expected):
    return ORIGIN.sub(lambda m: m.group(0).replace(f'"{m[1]}"', f'"{expected}"', 1),
                      identifier, count=1)


def run(args):
    import cv2
    from chipsuite import Algorithm3_4

    # OpenCV parallelism is applied across independent query crops below.
    cv2.setNumThreads(1)
    print("Loading the 90 nm native layout and registered SEM crops...", file=sys.stderr, flush=True)
    settings = published_settings(args.source)
    alg = configure(args.data_dir / "raw", settings)
    rows = pd.read_csv(args.data_dir / "cells.csv")
    pairs = planned_pairs(rows, args.seed)
    external = None
    if args.external is not None:
        external = pd.read_csv(args.external).copy()
        external = external[~external.cell_type.str.contains("FILL", case=False)].copy()
        external["split"] = "physical"
        external["counterfactual_type"] = ""
    meta = [rows[(rows.split == "train") & ~rows.cell_type.str.contains("FILL", case=False)], pairs]
    if external is not None:
        meta.append(external)
    metadata = pd.concat(meta, ignore_index=True)
    refs, queries = native_crops(alg, metadata)
    usable = []
    for row in pd.concat([pairs] if external is None else [pairs, external]).itertuples():
        if row.cell_id not in queries:
            continue
        _, identifier = queries[row.cell_id]
        other = alternate_id(identifier, row.counterfactual_type) if row.split != "physical" else None
        if alg.posinv_name(identifier) in refs and (other is None or alg.posinv_name(other) in refs):
            usable.append(dict(split=row.split, tile=row.tile, cell_id=row.cell_id,
                               cell_type=row.cell_type, counterfactual_type=row.counterfactual_type))
    usable = pd.DataFrame(usable)
    if usable.empty or not {"val", "test"} <= set(usable.split):
        raise ValueError("No matching validation/test native crops and training templates")
    rng = np.random.default_rng(args.seed + 109)
    selections = []
    for tile, batch in usable.groupby("tile", sort=True):
        if (batch.split == "physical").all() or args.per_tile <= 0 or len(batch) <= args.per_tile:
            selections.append(batch)
        else:
            selections.append(batch.iloc[np.sort(rng.choice(len(batch), args.per_tile, replace=False))])
    selections = pd.concat(selections, ignore_index=True)
    print(f"Native scoring of {len(selections)} cells...", file=sys.stderr, flush=True)
    masks = {key: alg.generate_via_mask(image)[1] for key, (image, _) in refs.items()}

    def score(row):
        evaluator = copy.copy(alg)
        image, identifier = queries[row.cell_id]
        query_mask = evaluator.generate_via_mask(image)[1]
        result = row._asdict()
        for case, target in [("nominal", identifier),
                             ("counterfactual", alternate_id(identifier, row.counterfactual_type))]:
            if case == "counterfactual" and row.split == "physical":
                continue
            key = evaluator.posinv_name(target)
            reference, reference_id = refs[key]
            result["template_" + case] = reference_id
            # Exhaust the exact upstream shift/rounding loop for a continuous
            # score. The original short-circuits on the first acceptable shift.
            d_image = min(r[0] for r in evaluator.sweep_correlate(image, reference, True, True))
            d_via = min(r[0] for r in evaluator.sweep_correlate(query_mask, masks[key], False, True))
            risk = max(d_image / IMAGE_THRESHOLD, d_via / VIA_THRESHOLD)
            result["image_error_" + case] = d_image
            result["via_error_" + case] = d_via
            result["risk_" + case] = risk
            result["published_alarm_" + case] = int(risk > 1)
            # Directly cross-check native bools from Algorithm3_4 on a
            # deterministic subset, including every confirmed physical case.
            if row.split == "physical" or int(row.cell_id.split("-")[-1]) % 23 == 0:
                evaluator.cell_templates = {key: reference}
                evaluator.cell_template_count = {key: 0}
                decision, _ = Algorithm3_4.analyze_bbox(evaluator, image, target)
                if decision != (risk > 1):
                    raise AssertionError(f"ChipSuite threshold disagreement for {row.cell_id}, {case}")
                result["direct_check_" + case] = 1
        return result

    confirmed_ids = set() if external is None else set(
        external.loc[external.is_known_functional_change == 1, "cell_id"])
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        scored = pd.DataFrame(pool.map(score, selections.itertuples(index=False)))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    val, test = [scored[scored.split == s] for s in ["val", "test"]]
    tuned = recall_threshold(val.risk_counterfactual.to_numpy())
    summary = {"commit": COMMIT, "seed": args.seed, "per_tile_cap": args.per_tile,
               "planned_functional_pairs": pairs.split.value_counts().to_dict(),
               "with_native_crop_and_both_oriented_templates": usable.split.value_counts().to_dict(),
               "scored": scored.split.value_counts().to_dict(),
               "training_templates": len(refs), "val_threshold": tuned,
               "published_settings_from_run_90nm_std": settings,
               "published_rule": "image_error > 0.123 or via_error > 0.006; equality passes",
               "template_policy": "First complete non-filler crop in training tile/placement order per type and original GDS orientation. Test and external crops are never templates.",
               "image_input": "Native full-resolution grayscale TIFF, ChipSuite GDS/MIST registration, power-line correction and cropping, frozen training references. No 32x64 resizing.",
               "direct_checks": {k: int(scored[k].fillna(0).sum())
                                 for k in scored.columns if k.startswith("direct_check_")}}
    for split, group in [("val", val), ("test", test)]:
        n, p = group.risk_nominal.to_numpy(), group.risk_counterfactual.to_numpy()
        summary[split] = {"published": operating(n, p, np.nextafter(1., np.inf)),
                          "val_tuned": operating(n, p, tuned), **discrimination(n, p)}
    if external is not None:
        physical = external[["cell_id", "tile", "cell_type", "is_known_functional_change"]].merge(
            scored.loc[scored.split == "physical", ["cell_id", "risk_nominal"]], on="cell_id", how="left")
        physical["status"] = [
            "scored" if np.isfinite(r.risk_nominal) else
            ("no_native_crop" if r.cell_id not in queries else "no_oriented_train_template")
            for r in physical.itertuples()]
        physical["published_alarm"] = (physical.risk_nominal > 1).where(
            physical.risk_nominal.notna()).astype("Int64")
        physical["val_tuned_alarm"] = (physical.risk_nominal >= tuned).where(
            physical.risk_nominal.notna()).astype("Int64")
        physical.to_csv(args.output_dir / "chipsuite_physical.csv", index=False)
        reached = physical.dropna(subset=["risk_nominal"])
        positive = reached[reached.is_known_functional_change == 1]
        negative = reached[reached.is_known_functional_change == 0]
        train_types = {key.split('"')[1] for key in refs}
        missing_ref = physical[physical.status == "no_oriented_train_template"]
        missing_type = int((~missing_ref.cell_type.isin(train_types)).sum())
        # Confirm the complete GDS reference was present on its expected
        # physical tile even for cells filtered out by upstream ROI handling.
        skipped = set(physical.loc[physical.status == "no_native_crop", "cell_id"])
        for tile, batch in external[external.cell_id.isin(skipped)].groupby("tile"):
            x, y = batch.iloc[0][["grid_x", "grid_y"]]
            element = alg.s.stitching[int(x), int(y)]
            candidate_origins = set()
            for _, _, _, bbox in alg.b.find_bboxes_converted(element, True):
                name, ox, oy = ORIGIN.match(bbox[2]).groups()
                candidate_origins.add((name, round(float(ox), 3), round(float(oy), 3)))
            if not all((r.cell_type, round(r.origin_x_um, 3), round(r.origin_y_um, 3))
                       in candidate_origins for r in batch.itertuples()):
                raise ValueError(f"GDS origin missing in native tile {tile}")
        summary["physical"] = {
            "known_positive": len(confirmed_ids), "positive_scored": len(positive),
            "nominal_eligible": len(physical) - len(confirmed_ids), "nominal_scored": len(negative),
            "published_tp": int(positive.published_alarm.sum()), "published_fp": int(negative.published_alarm.sum()),
            "val_tuned_tp": int(positive.val_tuned_alarm.sum()), "val_tuned_fp": int(negative.val_tuned_alarm.sum()),
            "unscored_known_positive": sorted(confirmed_ids - set(positive.cell_id)),
            "status": physical.status.value_counts().to_dict(),
            "coverage": {"eligible_functional_inputs": len(physical), "selected_external_tiles": int(physical.tile.nunique()),
                         "missing_native_roi_after_upstream_edge_or_powerline_filter": len(skipped),
                         "registered_native_inputs": len(physical) - len(skipped),
                         "missing_train_reference_any_orientation": missing_type,
                         "type_trained_but_requested_orientation_missing": len(missing_ref) - missing_type,
                         "registered_inputs_with_exact_template": len(reached)},
            "published_direct_checks": len(reached)}
    scored["val_tuned_alarm_nominal"] = (scored.risk_nominal >= tuned).astype(int)
    scored["val_tuned_alarm_counterfactual"] = (scored.risk_counterfactual >= tuned).where(
        scored.risk_counterfactual.notna()).astype("Int64")
    scored.to_csv(args.output_dir / "chipsuite_native.csv", index=False)
    (args.output_dir / "chipsuite_native.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary), file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "data/raw/ChipSuite")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--external", type=Path, help="External cells table with is_known_functional_change")
    parser.add_argument("--per-tile", type=int, default=30, help="0 scores all eligible pairs")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    load_source(args.source)
    # Upstream prints debug traces for every template sweep.
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        run(args)


if __name__ == "__main__":
    main()
