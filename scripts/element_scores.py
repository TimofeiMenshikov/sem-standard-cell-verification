"""Fit normal per-contact geometry and score new point sets for the UO/R180 template."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

from uo_yolo_pilot import geometry_score

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/element_study"
OLD = ROOT / "results/uo_study"
REF = "90-221972"
CASE = "90-330522"


def points(value):
    arr = np.asarray(value, dtype=np.float64).reshape(-1, 2)
    if not np.isfinite(arr).all():
        raise ValueError("Invalid contact coordinates")
    return arr


def correspond(query, ref, shift, radii):
    distance = cdist(ref + shift, query)
    ok = distance <= radii[:, None]
    row, col = linear_sum_assignment(np.where(ok, distance, 1e6))
    valid = ok[row, col]
    return row[valid], col[valid]


def align(query, ref, radii):
    # Start with exactly the original detector's translation estimate.
    old_score, shift = geometry_score(query, ref)
    for _ in range(3):
        slots, found = correspond(query, ref, shift, radii)
        if not len(slots):
            break
        updated = np.median(query[found] - ref[slots], axis=0)
        if np.linalg.norm(updated - shift) <= 1e-6:
            break
        shift = updated
    slots, found = correspond(query, ref, shift, radii)
    observed = np.full_like(ref, np.nan)
    observed[slots] = query[found]
    extras = np.setdiff1d(np.arange(len(query)), found)
    return dict(observed=observed, shift=shift, extras=query[extras], rms=old_score)


def fit_geometry(rows, sets, ref):
    separation = cdist(ref, ref)
    np.fill_diagonal(separation, np.inf)
    radii = separation.min(axis=1) / 2
    tr = rows[(rows.split == "train") & (rows.cell_id != REF)]
    residuals = []
    for r in tr.itertuples():
        a = align(sets[r.cell_id], ref, radii)
        residuals.append(a["observed"] - (ref + a["shift"]))
    all_offsets = np.stack(residuals)
    detection_rate = np.isfinite(all_offsets[:, :, 0]).mean(axis=0)
    stable = detection_rate >= 0.8
    if not stable.any():
        raise ValueError("No repeatedly visible reference sites in training")
    bias = np.zeros_like(ref)
    bias[stable] = np.nanmedian(all_offsets[:, stable], axis=0)
    scale = np.ones(len(ref))
    centered = np.linalg.norm(all_offsets[:, stable] - bias[stable], axis=2)
    scale[stable] = np.maximum(1.0, np.nanquantile(centered, 0.9, axis=0))
    return dict(
        reference=ref.tolist(),
        radii=radii.tolist(),
        stable=stable.tolist(),
        training_median_offset=bias.tolist(),
        normal_scale_px=scale.tolist(),
        presence_in_training=detection_rate.tolist(),
    )


def measure(query, model):
    ref = points(model["reference"])
    a = align(query, ref, np.asarray(model["radii"]))
    expected = ref + a["shift"] + np.array(model["training_median_offset"])
    raw = np.linalg.norm(a["observed"] - (ref + a["shift"]), axis=1)
    residual = np.linalg.norm(a["observed"] - expected, axis=1)
    z = residual / np.array(model["normal_scale_px"])
    stable = np.asarray(model["stable"])
    matched = stable & np.isfinite(z)
    cell = dict(
        position_score=float(z[matched].max(initial=0)),
        simple_max_px=float(raw[matched].max(initial=0)),
        missing=int((stable & ~matched).sum()),
        extra=len(a["extras"]),
        rms=a["rms"],
    )
    sites = pd.DataFrame(
        dict(
            slot=np.arange(1, len(ref) + 1),
            stable=stable.astype(int),
            expected_x=expected[:, 0],
            expected_y=expected[:, 1],
            observed_x=a["observed"][:, 0],
            observed_y=a["observed"][:, 1],
            raw_displacement_px=raw,
            residual_px=residual,
            normal_scale_px=model["normal_scale_px"],
            z=z,
        )
    )
    return cell, sites, a["extras"]


def apply_rule(cells, model):
    limits = model["limits"]
    cells["position_alarm"] = (cells.position_score > limits["position_score"]).astype(
        int
    )
    cells["presence_alarm"] = (
        (cells.missing > limits["missing"]) | (cells.extra > limits["extra"])
    ).astype(int)
    cells["element_alarm"] = (cells.position_alarm | cells.presence_alarm).astype(int)
    cells["simple_alarm"] = (
        (cells.simple_max_px > limits["simple_max_px"])
        | cells.presence_alarm.astype(bool)
    ).astype(int)
    cells["rms_alarm"] = (cells.rms > model["rms_threshold"]).astype(int)


def study():
    OUT.mkdir(exist_ok=True, parents=True)
    rows = pd.read_csv(OUT / "points.csv.gz")
    assert (
        rows.cell_id.is_unique
        and not rows[rows.split.isin(["train", "val"])].known_change.any()
    )
    sets = {r.cell_id: points(json.loads(r.points_xy)) for r in rows.itertuples()}
    ref = sets[REF]
    ref = ref[np.lexsort((ref[:, 0], ref[:, 1]))]
    model = fit_geometry(rows, sets, ref)
    model.update(
        type="UO",
        orientation="R180",
        reference_id=REF,
        method="Single shared detector, median-translation alignment, one-to-one assignment within half the nearest-neighbor separation for each reference slot. Fit median XY offsets and 90th percentile radial deviations, with a 1px scale floor, on 71 nominal train examples. Stable slots detected in at least 80% of these. For each channel use a strict cutoff at its maximum across nominal validation cells. Positional calibration uses the largest standardized deviation over stable matched sites per cell.",
    )
    cells, site_tables = [], []
    for r in rows.itertuples():
        if r.cell_id == REF:
            continue
        cell, sites, extra = measure(sets[r.cell_id], model)
        key = dict(cell_id=r.cell_id, split=r.split, known_change=int(r.known_change))
        cells.append(
            dict(**key, tile=r.tile, **cell, extra_points_xy=json.dumps(extra.tolist()))
        )
        site_tables.append(sites.assign(**key))
    cells = pd.DataFrame(cells)
    sites = pd.concat(site_tables, ignore_index=True)
    val = cells[cells.split == "val"]
    assert len(val) == 47 and not val.known_change.any()
    model["limits"] = {
        k: float(val[k].max())
        for k in ("position_score", "simple_max_px", "missing", "extra")
    }
    old = json.loads((OLD / "yolo_summary.json").read_text())
    model["rms_threshold"] = old["geometry_threshold_px"]
    archived = pd.read_csv(OLD / "yolo_geometry.csv").set_index("cell_id")
    original = cells.cell_id.isin(archived.index)
    np.testing.assert_allclose(
        cells.loc[original, "rms"],
        archived.loc[cells.loc[original, "cell_id"], "geometry_px"],
        atol=0.03,
    )
    # Archived scores were computed before rounding the YOLO centers to 0.01 px.
    cells.loc[original, "rms"] = archived.loc[
        cells.loc[original, "cell_id"], "geometry_px"
    ].to_numpy()
    apply_rule(cells, model)
    sites["slot_alarm"] = (
        sites.z.gt(model["limits"]["position_score"]) & sites.stable.eq(1)
    ).astype(int)
    sites.to_csv(OUT / "site_scores.csv.gz", index=False, float_format="%.8g")
    cells.to_csv(OUT / "cell_scores.csv", index=False, float_format="%.8g")
    (OUT / "geometry_model.json").write_text(json.dumps(model, indent=2) + "\n")
    summary = dict(
        position_threshold=model["limits"]["position_score"],
        training_cells=len(rows[rows.split == "train"]) - 1,
        validation_cells=len(val),
        stable_sites=sum(model["stable"]),
        limits=model["limits"],
        methods={},
    )
    for name in ("rms_alarm", "simple_alarm", "element_alarm"):
        groups = {}
        for group, splits in (
            ("original_test", ["test"]),
            ("extra", ["extra"]),
            ("all_test", ["test", "extra"]),
        ):
            subset = cells[cells.split.isin(splits)]
            pos = subset.known_change.astype(bool)
            groups[group] = dict(
                found=int(subset.loc[pos, name].sum()),
                known=int(pos.sum()),
                false_alarms=int(subset.loc[~pos, name].sum()),
                ordinary=int((~pos).sum()),
            )
        summary["methods"][name] = groups
    summary["uo"] = cells[cells.cell_id == CASE].to_dict(orient="records")[0]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


def inspect(path):
    model = json.loads((OUT / "geometry_model.json").read_text())
    cell, sites, extras = measure(points(json.loads(path.read_text())), model)
    cells = pd.DataFrame([cell])
    apply_rule(cells, model)
    print(cells.to_string(index=False))
    print(
        sites.loc[
            sites.stable.eq(1), ["slot", "observed_x", "observed_y", "residual_px", "z"]
        ]
        .sort_values("z", ascending=False)
        .to_string(index=False)
    )
    if len(extras):
        print("Unmatched observed contacts (native x, y):", extras.tolist())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--points",
        type=Path,
        help="Inspect a single UO/R180 array of native ROI coordinates [[x,y], ...] using the fitted model.",
    )
    args = parser.parse_args()
    if args.points is None:
        study()
    else:
        inspect(args.points)
