# /// script
# requires-python = ">=3.10,<3.11"
# dependencies = ["numpy==1.23.0", "gdspy==1.6.11", "imutils==0.5.4", "opencv-python-headless==4.6.0.66"]
# ///
"""Repeat neural/native discrepancies against separate oriented native-resolution training examples.

Reproduce with uv run --script scripts/uo_repair.py, following the full-chip instructions.
The exploratory rule is fixed across all types. Candidate selection and reference selection
never use the six published positive locations; those labels are read for evaluation.
"""

import argparse
import collections
import contextlib
import csv
import gzip
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from full_chipsuite import CACHE, OUTPUT, RAW, ROOT, geometry, grid, hough_path, inventory, note, read_settings, upstream
from full_chipsuite_score import extract_refs, matching, native_algorithm, rois, template_locations, training_members

DEST = ROOT / "results/uo_study"
NEURAL = "expanded_combined"
MAX_ADDITIONAL = 3


def structural_alarm(image_flag, via_flag, neural_flag):
    """Combine valid thresholded flags for a single physical cell or aligned arrays."""
    inputs = [np.asarray(signal) for signal in (image_flag, via_flag, neural_flag)]
    if any(signal.dtype != np.bool_ or signal.shape != inputs[0].shape for signal in inputs):
        raise ValueError("Supply three aligned boolean decisions. Handle unsupported cells separately.")
    image, via, neural = inputs
    return via | (image & neural)


def write_csv(name, rows):
    with (DEST / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cohort():
    with np.load(OUTPUT / "baseline_flags.npz") as data:
        native = data["frozen_alarm"]
        seen_tile = data["observed_tile"]
        tile_names = data["tile_names"]
        common = np.logical_and.reduce([np.isfinite(data[name + "_alarm"])
                                        for name in ("frozen", "online", "extended", "leave_one_out")])
    with np.load(OUTPUT / "neural_scores.npz") as data:
        score = data[NEURAL]
        for name in ["original_mlp", "original_cnn", "expanded_cnn", "original_pair_single",
                     "original_pair_multi", "expanded_pair_single", "expanded_pair_multi",
                     "expanded_combined", "train_bank_pair"]:
            common &= np.isfinite(data[name])
    with np.load(OUTPUT / "template_scores.npz") as data:
        for name in data.files:
            common &= np.isfinite(data[name])
    common &= np.isfinite(np.load(OUTPUT / "peer_pair_score.npy", mmap_mode="r"))
    threshold = json.loads((OUTPUT / "neural_methods.json").read_text())["thresholds"][NEURAL]
    nn = score >= threshold
    fresh, novel = np.zeros(len(score), bool), np.zeros(len(score), bool)
    with gzip.open(ROOT / "data/full_chip/cells.csv.gz", "rt") as f:
        for i, r in enumerate(csv.DictReader(f)):
            if int(r["row_id"]) != i:
                raise ValueError("GDS row order changed")
            fresh[i] = r["fresh"] == "1" and r["is_filler"] == "0"
            novel[i] = r["new_area"] == "1" and r["is_filler"] == "0"
    shared = fresh & np.isfinite(native) & np.isfinite(score)
    return native == 1, nn, shared, common & shared, novel & shared, seen_tile, tile_names, threshold


def additional_templates(locations, plan, primary, keys, geo):
    train = training_members()
    choices = {k: [] for k in keys}
    occupied = {k: {primary[k][0]} for k in keys}
    for pos in locations:
        name = plan[pos][0]
        if name not in train:
            continue
        for i, x, y, x1, y1 in locations[pos].get("std", ()):
            key = int(geo["key"][i])
            if key not in choices or len(choices[key]) == MAX_ADDITIONAL or i not in train[name]:
                continue
            if pos not in occupied[key]:
                choices[key].append((pos, int(i), int(x), int(y), int(x1), int(y1)))
                occupied[key].add(pos)
    return choices


def native_pairs(idx, recorded, tile_names):
    upstream()
    geo, st = geometry(), grid()
    plan = inventory(geo, st)
    if any(not hough_path(*pos).is_file() for pos in plan):
        raise SystemExit("First run scripts/full_chipsuite.py --stage hough in the native environment")
    locations = rois(geo, st, plan, partial=True)
    by_name = {v[0]: p for p, v in plan.items()}
    keys = set(geo["key"][idx])
    primary = template_locations(geo, plan, locations)["frozen"]
    extra = additional_templates(locations, plan, primary, keys, geo)
    setting = read_settings()
    alg = native_algorithm("std", setting)
    banks = {"primary": {key: primary[key] for key in keys}}
    for j in range(MAX_ADDITIONAL):
        banks[str(j)] = {k: v[j] for k, v in extra.items() if j < len(v)}
    buffers = extract_refs(banks, plan, alg)
    by_tile = collections.defaultdict(list)
    for i in idx:
        pos = by_name[tile_names[recorded[i]]]
        by_tile[pos].append(i)
    for pos, wanted in by_tile.items():
        name = plan[pos][0]
        queries = {int(r[0]): r[1:] for r in locations[pos]["std"]}
        img = cv2.imread(str(RAW / "tiles" / name), cv2.IMREAD_GRAYSCALE)
        for i in wanted:
            x0, y0, x1, y1 = queries[i]
            crop = img[y0:y1, x0:x1].copy()
            key = int(geo["key"][i])
            mask = alg.generate_via_mask(crop)[1]
            seen = set()
            for rank, loc in enumerate([primary[key], *extra[key]]):
                refpos, ref_id = loc[:2]
                if ref_id == i or refpos in seen:
                    raise ValueError(f"Reference leakage for {i}")
                seen.add(refpos)
                image_ref, via_ref, image_pad, via_pad = buffers[loc]
                alg.correlation_value = setting["std"]["set_correlation_value"][0]
                image_ok = matching(alg, crop, image_ref, image_pad, True)
                alg.correlation_value = setting["std"]["set_via_correlation_value"][0]
                via_ok = matching(alg, mask, via_ref, via_pad, False)
                yield dict(row_id=int(i), cell_id=f"90-{i:06d}", tile=name,
                           expected=geo["keys"][key].split('"')[1], ref_rank=rank,
                           ref_id=f"90-{ref_id:06d}", ref_tile=plan[refpos][0],
                           image_flag=int(not image_ok), via_flag=int(not via_ok),
                           native_flag=int(not(image_ok and via_ok)))


def majority(count, n, on_tie):
    return count*2 > n or (count*2 == n and on_tie)


def counterfactual_control(neural_threshold):
    """The earlier paired test supplies two independently stored native stage errors."""
    def key(r):
        return (r["cell_id"], r["tile"], r["cell_type"], r["counterfactual_type"])
    with gzip.open(ROOT / "results/pair_study/original_test_pairs.csv.gz", "rt") as f:
        neural = {key(r): r for r in csv.DictReader(f)}
    with (ROOT / "results/chipsuite_native.csv").open() as f:
        native = [r for r in csv.DictReader(f) if r["split"] == "test"]
    if not all(key(r) in neural for r in native) or len({key(r) for r in native}) != len(native):
        raise ValueError("Counterfactual controls do not match previous neural test records")
    output = []
    for kind, column in [("nominal", "original"), ("counterfactual", "counterfactual")]:
        decisions = collections.Counter()
        for r in native:
            image = float(r["image_error_" + kind]) > 0.123
            via = float(r["via_error_" + kind]) > 0.006
            nn = float(neural[key(r)][NEURAL + "_" + column]) >= neural_threshold
            if bool(float(r["published_alarm_" + kind])) != (image or via):
                raise ValueError("Native flags on archival controls disagree with their stage errors")
            decisions.update(dict(neural_ensemble=nn, native_train_reference=(image or via),
                                  primary_via_only=via, primary_via_or_neural_confirmed_image=int(structural_alarm(image,via,nn))))
        output.extend(dict(case=kind, method=m, total=len(native), alarms=int(v)) for m,v in decisions.items())
    write_csv("repair_counterfactual_control.csv", output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-comparisons", action="store_true",
                        help="Recompute summaries from the saved stage decisions")
    args = parser.parse_args()
    DEST.mkdir(parents=True, exist_ok=True)
    CACHE.mkdir(parents=True, exist_ok=True)
    native, nn, shared, common, novel, selected, tilenames, neural_threshold = cohort()
    candidates = np.flatnonzero(shared & (native | nn))
    if args.from_comparisons:
        with (DEST / "repair_comparisons.csv").open() as f:
            pairs = list(csv.DictReader(f))
        for r in pairs:
            for name in ("row_id", "ref_rank", "image_flag", "via_flag", "native_flag"):
                r[name] = int(r[name])
    else:
        note(f"Rechecking {len(candidates)} candidate cells against the original and up to three other train fields")
        with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
            pairs = list(native_pairs(candidates, selected, tilenames))
        pairs.sort(key=lambda r: (r["row_id"], r["ref_rank"]))
        write_csv("repair_comparisons.csv", pairs)
    by_row = collections.defaultdict(list)
    for r in pairs:
        by_row[r["row_id"]].append(r)
    if set(by_row) != set(candidates):
        raise ValueError("Reference decisions cover a different candidate set")
    repeat = np.zeros(len(shared), bool)
    repeat_via = np.zeros(len(shared), bool)
    primary_via = np.zeros(len(shared), bool)
    primary_image = np.zeros(len(shared), bool)
    for i in candidates:
        base, *rest = by_row[i]
        if base["native_flag"] != native[i]:
            raise ValueError(f"Original native decision differs for {i}")
        primary_via[i] = base["via_flag"]
        primary_image[i] = base["image_flag"]
        repeat[i] = majority(sum(r["native_flag"] for r in rest), len(rest), native[i])
        repeat_via[i] = majority(sum(r["via_flag"] for r in rest), len(rest), base["via_flag"])
    flags = {
        "neural_ensemble": nn,
        "native_train_reference": native,
        "union": nn | native,
        "intersection": nn & native,
        "primary_via_only": primary_via,
        "primary_image_only": primary_image,
        "primary_via_or_neural_confirmed_image": structural_alarm(primary_image, primary_via, nn),
        "native_alarm_confirmed_by_other_fields": native & repeat,
        "either_alarm_confirmed_by_other_fields": (nn | native) & repeat,
        "both_or_disagreement_confirmed_by_other_fields": (native & nn) | ((native ^ nn) & repeat),
        "both_or_disagreement_confirmed_by_other_via_masks": (native & nn) | ((native ^ nn) & repeat_via),
    }
    truth = np.zeros(len(shared), bool)
    with (ROOT / "data/confirmed_cases.csv").open() as f:
        for r in csv.DictReader(f):
            if r["change_kind"] == "functional":
                truth[int(r["cell_id"][3:])] = True
    if truth.sum() != 6 or not shared[truth].all() or not common[truth].all():
        raise ValueError("Expected all six known functional substitutions in both test cohorts")
    structural = flags["primary_via_or_neural_confirmed_image"]
    write_csv("repair_alerts.csv", [
        dict(cell_id=by_row[i][0]["cell_id"], expected=by_row[i][0]["expected"],
             known_change=int(truth[i]), in_previous_common=int(common[i]), image_flag=int(primary_image[i]),
             via_flag=int(primary_via[i]), neural_flag=int(nn[i]), hybrid_flag=int(structural[i]))
        for i in candidates])
    counterfactual_control(neural_threshold)
    table = []
    for scope, keep in [("fresh_paired", shared), ("fresh_previous_common", common), ("new_paired", novel)]:
        for method, flag in flags.items():
            pos, neg = keep & truth, keep & ~truth
            table.append(dict(scope=scope, method=method, ordinary=int(neg.sum()),
                              known=int(pos.sum()), tp=int((pos & flag).sum()), fp=int((neg & flag).sum()),
                              recovered_vs_neural=int((pos & flag & ~nn).sum()),
                              added_fp_vs_neural=int((neg & flag & ~nn).sum()),
                              removed_fp_vs_neural=int((neg & ~flag & nn).sum())))
    write_csv("repair_results.csv", table)
    write_csv("repair_cases.csv", [
        dict(cell_id=f"90-{i:06d}", expected=by_row[i][0]["expected"],
             extra_tested=len(by_row[i])-1, extra_native_alarms=sum(r["native_flag"] for r in by_row[i][1:]),
             extra_via_alarms=sum(r["via_flag"] for r in by_row[i][1:]),
             **{k:int(v[i]) for k,v in flags.items()})
        for i in np.flatnonzero(truth)])
    summary = dict(
        neural=NEURAL, neural_threshold=neural_threshold, image_threshold=0.123, via_threshold=0.006,
        reference_selection="First training instances from up to three other distinct TIFFs of the same GDS type and orientation, in original ChipSuite traversal order; exclude primary reference field.",
        retest_rule="When native and neural disagree, use absolute majority among additional native decisions. An exact tie or no additional reference falls back to primary native decision.",
        structural_rule="Raise an alarm on primary via disagreement; require the neural ensemble to corroborate a primary grayscale-only disagreement. Original thresholds throughout.",
        repair_alerts_csv="One row per union candidate on fresh_paired. Filter hybrid_flag=1 for the review queue. Other scored cells have all four flags false.",
        candidate_count=len(candidates),
        additional_reference_counts=dict(collections.Counter(len(v)-1 for v in by_row.values())),
        primary_native_flags_reproduced=len(by_row),
        evaluation="Single previously inspected 90 nm die and previously inspected six test positives; fresh excludes all training/validation fields. New-only has no positive examples.",
    )
    (DEST / "repair_method.json").write_text(json.dumps(summary, indent=2)+"\n")
    for r in table:
        if r["scope"] == "fresh_previous_common":
            note(r["method"], r["tp"], r["fp"])


if __name__ == "__main__":
    main()
