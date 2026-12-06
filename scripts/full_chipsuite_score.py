"""Score native full-resolution ChipSuite ROIs and preserve unsupported placements explicitly."""

import collections
import copy
import csv
import functools
import gzip
import json
import os
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from full_chipsuite import (
    CACHE,
    COMMIT,
    OUTPUT,
    RAW,
    ROOT,
    bounds,
    hough_path,
    note,
    read_settings,
)


def order(plan):
    start = (10, 10)
    return sorted(plan, key=lambda p: ((p[1], p[0]) < start, p[1], p[0]))


def roi_table(ids, geom, power_lines, box, cuts, std):
    """Integer ROI bounds equivalent to upstream Algorithm.analyze_tile (DIR_Y)."""
    cx, cy, maxx, maxy = box
    left, top, right, bottom = cuts
    bx = geom[:, 0] + left
    by = geom[:, 1] + top
    bw = geom[:, 2] - left - right
    bh = geom[:, 3] - top - bottom
    ok = np.ones(len(ids), bool)
    if std:
        ok &= (
            np.minimum(maxy - cy, np.maximum(0, by - cy + bh)) - np.maximum(0, by - cy)
            >= bh
        )
        ok &= (
            np.minimum(maxx - cx, np.maximum(0, bx - cx + bw)) - np.maximum(0, bx - cx)
            >= bw
        )
    if power_lines:
        lines = np.asarray(power_lines)
        mid = bx + bw / 2 - cx
        j = np.searchsorted(lines, mid, side="right") - 1
        ok &= (j >= 0) & (j + 1 < len(lines))
        if len(lines) < 2:
            return np.empty((0, 5), np.int32)
        j = np.clip(j, 0, len(lines) - 2)
        bx = lines[j] + cx + left
        bw = lines[j + 1] - lines[j] - left - right
    x0 = np.clip(bx, cx, maxx)
    y0 = np.clip(by, cy, maxy)
    x1 = np.clip(bx + bw, cx, maxx)
    y1 = np.clip(by + bh, cy, maxy)
    ok &= (bw > 0) & (bh > 0) & (2 * (x1 - x0) >= bw) & (2 * (y1 - y0) >= bh)
    return np.column_stack((ids[ok], x0[ok], y0[ok], x1[ok], y1[ok])).astype(np.int32)


def rois(geo, st, plan, partial=False):
    from chipsuite import PowerLineDetector2, PowerLineDetector

    settings = read_settings()
    detectors = {t: PowerLineDetector2() for t in ("std", "fill")}
    for d in detectors.values():
        d.set_values(2, 1, 120, 0.9, 0.8)
        d.direction = PowerLineDetector.DIR_Y
    out = {}
    checks = []
    for pos in order(plan):
        name, ids, geom = plan[pos]
        if partial and not hough_path(*pos).exists():
            continue
        out[pos] = {}
        with np.load(hough_path(*pos)) as archive:
            for kind, d in detectors.items():
                cuts = settings[kind]["set_cell_crop"]
                if kind not in archive:
                    continue
                if kind == "std":
                    qidx, qgeom = ids, geom
                else:
                    is_fill = geo["fill"][ids]
                    qidx, qgeom = ids[is_fill], geom[is_fill]
                box = bounds(qgeom)
                x0, y0, x1, y1 = box
                blank = np.broadcast_to(np.uint8(0), (y1 - y0, x1 - x0))
                lines = archive[kind]
                check = pos in (
                    (10, 10),
                    (29, 10),
                    (37, 17),
                    (28, 29),
                    (6, 6),
                    (15, 35),
                )
                before = copy.copy(d) if check else None
                filtered = d.filter_lines(blank, lines if len(lines) else None)
                if kind == "std":
                    is_std = ~geo["fill"][qidx]
                    qidx, qgeom = qidx[is_std], qgeom[is_std]
                out[pos][kind] = roi_table(
                    qidx, qgeom, filtered, box, cuts, kind == "std"
                )
                if check:
                    count = verify_roi_sample(
                        geo, st, pos, plan, kind, before, out[pos][kind]
                    )
                    checks.append(dict(grid=list(pos), kind=kind, crops_verified=count))
    if not partial:
        (OUTPUT / "baseline_roi_verification.json").write_text(
            json.dumps(checks, indent=2) + "\n"
        )
    return out


def training_members():
    by_tile = collections.defaultdict(set)
    for path in (ROOT / "data/cells.csv", ROOT / "data/expanded/train_extra.csv"):
        with path.open() as stream:
            for r in csv.DictReader(stream):
                if r["split"] == "train":
                    by_tile[r["tile"]].add(int(r["cell_id"][3:]))
    return by_tile


def template_locations(geo, plan, locations):
    train = training_members()
    banks = {"frozen": {}, "online": {}}
    for pos in locations:
        tile = plan[pos][0]
        allowed = train.get(tile, set())
        for row in locations[pos].get("std", ()):
            idx = int(row[0])
            k = int(geo["key"][idx])
            loc = (pos, *map(int, row))
            banks["online"].setdefault(k, loc)
            if idx in allowed:
                banks["frozen"].setdefault(k, loc)
    return banks


def native_algorithm(kind, settings):
    from chipsuite import (
        Algorithm2,
        Algorithm3_4,
        PowerLineDetector2,
        PowerLineDetector,
    )

    alg = (Algorithm3_4 if kind == "std" else Algorithm2)(
        None, True, PowerLineDetector2()
    )
    alg.p.direction = PowerLineDetector.DIR_Y
    for s, values in settings[kind].items():
        getattr(alg, s)(*values)
    if kind == "std":
        alg.fillers = set()
        alg.min_corrs = []
    return alg


def extract_refs(banks, plan, alg):
    refs = {}
    bypos = collections.defaultdict(list)
    for choices in banks.values():
        for loc in choices.values():
            pos = loc[0]
            bypos[pos].append(loc)
    for pos, items in bypos.items():
        img = cv2.imread(str(RAW / "tiles" / plan[pos][0]), cv2.IMREAD_GRAYSCALE)
        for loc in set(items):
            _, idx, x0, y0, x1, y1 = loc
            patch = img[y0:y1, x0:x1].copy()
            mask = alg.generate_via_mask(patch)[1]

            def pad_small(img):
                return cv2.copyMakeBorder(
                    img, 20, 20, 20, 20, cv2.BORDER_CONSTANT, value=127
                )

            refs[loc] = (
                patch,
                mask,
                pad_small(alg.image_preprocess(patch)),
                pad_small(mask),
            )
    return refs


def matching(alg, crop, ref, small, preprocess):
    # The published code searches a reference padded by 150 px. A passing match
    # in its central region is sufficient for the exact binary rule. Restrict
    # the first search to that region, retaining 20 px of identical padding.
    # Use a conservative numerical margin and recompute the residual at the
    # candidate location in float64. Otherwise fall back to the original sweep.
    tail = -min(alg.cy1, 0) - min(alg.cy2, 0)
    q = crop[: crop.shape[0] - tail, :]
    if q.size and all(a <= b for a, b in zip(q.shape, small.shape)):
        q = alg.image_preprocess(q) if preprocess else q
        response = cv2.matchTemplate(small, q, cv2.TM_SQDIFF_NORMED)
        d, _, (x, y), _ = cv2.minMaxLoc(response)
        limit = alg.correlation_value - 0.0001
        if d < limit:
            a = q.astype(np.float64)
            b = small[y : y + len(q), x : x + q.shape[1]].astype(np.float64)
            delta = a - b
            den = np.sqrt(np.einsum("ij,ij->", a, a) * np.einsum("ij,ij->", b, b))
            if den > 0 and np.einsum("ij,ij->", delta, delta) < limit * den:
                return True
    return any(ok for _, ok in alg.sweep_correlate(crop, ref, preprocess, True))


def score_tile(pos, data):
    from chipsuite import Algorithm2, Algorithm3_4

    geo, plan, locations, banks, refs, settings, folder = data
    std = native_algorithm("std", settings)
    fill = native_algorithm("fill", settings)
    tile = plan[pos][0]
    image = cv2.imread(str(RAW / "tiles" / tile), cv2.IMREAD_GRAYSCALE)
    path = folder / f"{pos[0]}_{pos[1]}.npy"
    saved = {}
    if path.exists():
        saved = {int(idx): (int(fr), int(on)) for idx, fr, on in np.load(path)}
    flags = []
    for idx, x0, y0, x1, y1 in locations[pos].get("std", ()):
        k = geo["key"][idx]
        mask = None
        decisions = {}
        if idx in saved:
            fr, on = saved[idx]
            if fr != -2 or k not in banks["frozen"]:
                flags.append((idx, fr, on))
                continue
            decisions[banks["online"][k]] = on
        crop = image[y0:y1, x0:x1].copy()
        for label in ("frozen", "online"):
            loc = banks[label].get(k)
            if loc is None or loc in decisions:
                continue
            if pos == loc[0] and idx == loc[1]:
                decisions[loc] = (
                    2  # stored reference, not an independent scored observation
                )
                continue
            ref, refmask, refsmall, masksmall = refs[loc]
            std.correlation_value = settings["std"]["set_correlation_value"][0]
            image_match = matching(std, crop, ref, refsmall, True)
            via_match = False
            if image_match:
                if mask is None:
                    mask = std.generate_via_mask(crop)[1]
                std.correlation_value = settings["std"]["set_via_correlation_value"][0]
                via_match = matching(std, mask, refmask, masksmall, False)
            alarm = int(not (image_match and via_match))
            decisions[loc] = alarm
            # Compare original Algorithm3_4's unmodified call with the cached-template scorer.
            if (
                idx % 1009 == 0
                or alarm
                or pos in ((10, 10), (37, 17), (29, 10), (6, 6))
            ):
                identifier = 'CellReference ("X", at (0, 0), rotation None, magnification None, reflection False)'
                key = std.posinv_name(identifier)
                std.cell_templates = {key: ref}
                std.cell_template_count = {key: 0}
                std.correlation_value = settings["std"]["set_correlation_value"][0]
                actual, _ = Algorithm3_4.analyze_bbox(std, crop, identifier)
                if actual != bool(alarm):
                    raise RuntimeError(f"Native disagreement: {pos} row {idx}")
        fr = decisions.get(banks["frozen"].get(k), -2)
        on = decisions[banks["online"][k]]
        flags.append((idx, fr, on))
    for idx, x0, y0, x1, y1 in locations[pos].get("fill", ()):
        if idx in saved:
            flags.append((idx, *saved[idx]))
            continue
        crop = image[y0:y1, x0:x1].copy()
        flag, _ = Algorithm2.analyze_bbox(fill, crop, str(idx))
        flags.append((idx, int(flag), int(flag)))
    path = folder / f"{pos[0]}_{pos[1]}.npy"
    temp = path.with_suffix(".tmp.npy")
    np.save(temp, np.array(flags, dtype=np.int32).reshape(-1, 3))
    temp.replace(path)


def run_score(geo, st, plan, workers, partial=False, prefix=False, start=0, end=None):
    if prefix:
        use = {}
        for pos in order(plan):
            if not hough_path(*pos).exists():
                break
            use[pos] = plan[pos]
        plan = use
    out = CACHE / ("score_pilot" if partial else "scores")
    out.mkdir(exist_ok=True)
    locs = rois(geo, st, plan, partial)
    note(
        "Available ROI fields",
        len(locs),
        "native observations",
        sum(len(g) for modes in locs.values() for g in modes.values()),
    )
    banks = template_locations(geo, plan, locs)
    settings = read_settings()
    refs = extract_refs(banks, plan, native_algorithm("std", settings))
    note(
        "Training templates",
        len(banks["frozen"]),
        "full scan templates",
        len(banks["online"]),
    )
    # Parallel disjoint shards share the full reference bank. The open-ended
    # shard writes both manifests. Other shards avoid duplicate work once
    # those outputs exist; their per-cell scores use the same in-memory bank.
    need_manifests = end is None or not (OUTPUT / "baseline_references.csv").exists()
    if not partial and not prefix and need_manifests:
        crosscheck_references(geo, plan, locs, banks, refs, settings)
        with (OUTPUT / "baseline_references.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["policy", "orientation_key", "cell_id", "tile"])
            for label, bank in banks.items():
                for key, loc in sorted(bank.items()):
                    writer.writerow(
                        [label, geo["keys"][key], f"90-{loc[1]:06d}", plan[loc[0]][0]]
                    )
    selected = [k for k in locs if not (out / f"{k[0]}_{k[1]}.npy").exists()]
    if not partial and not prefix:
        for pos in locs:
            path = out / f"{pos[0]}_{pos[1]}.npy"
            if path.exists():
                a = np.load(path)
                missing = a[a[:, 1] == -2, 0]
                if any(k in banks["frozen"] for k in set(geo["key"][missing])):
                    selected.append(pos)
    fields = set(list(locs)[start:end])
    selected = [pos for pos in selected if pos in fields]
    if partial:
        selected = selected[:6]
    data = (geo, plan, locs, banks, refs, settings, out)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for n, _ in enumerate(
            pool.map(functools.partial(score_tile, data=data), selected), 1
        ):
            if n == 1 or n % 20 == 0 or n == len(selected):
                note("Scored", n, "/", len(selected))


def verify_roi_sample(geo, st, pos, plan, kind, before, expected):
    """Replay original analyze_tile and compare both the GDS IDs and every pixel."""
    from chipsuite import Algorithm, BboxGenerator

    img = cv2.imread(str(RAW / "tiles" / plan[pos][0]), cv2.IMREAD_GRAYSCALE)
    expected_map = {int(idx): (x0, y0, x1, y1) for idx, x0, y0, x1, y1 in expected}
    ids = plan[pos][1]
    boxes = [(None, bool(geo["fill"][i]), int(i), None, geo["extent"][i]) for i in ids]
    b = BboxGenerator(boxes, st)
    b.set_corr_x(
        lambda x, y, px: round(
            px - (st.t_width - x) * y * 170 / (st.t_width * st.t_height)
        )
    )
    alg = native_algorithm(kind, read_settings())
    alg.s = st
    alg.b = b
    alg.p = before
    alg.bboxes_on_edge = kind == "fill"
    observed = set()

    def capture(patch, idx):
        if kind == "std" and geo["fill"][idx]:
            return False, None
        x0, y0, x1, y1 = expected_map[idx]
        if not np.array_equal(img[y0:y1, x0:x1], patch):
            raise AssertionError(f"Native crop mismatch {pos} {idx}")
        observed.add(idx)
        return False, None

    alg.analyze_bbox = capture
    alg.analyze_tile(
        *pos,
        Algorithm.MODE_DEFAULT if kind == "fill" else Algorithm.MODE_ONLY_CELLS + 1,
    )
    assert observed == set(expected_map), (pos, kind, len(observed), len(expected_map))
    return len(observed)


def report(geo, plan):
    types = ("frozen", "online", "extended", "leave_one_out")
    n = len(geo["key"])
    preferred = np.empty(n, np.int16)
    target = np.zeros(n, bool)
    idx_of = {pos: i for i, pos in enumerate(order(plan))}
    tilenames = [plan[pos][0] for pos in idx_of]
    type_by_key = [s.split('"')[1] for s in geo["keys"]]
    angle_by_key = [180 if ", rotation 180.0," in s else 0 for s in geo["keys"]]
    reflection_by_key = [int(s.endswith("reflection True)")) for s in geo["keys"]]
    with gzip.open(ROOT / "data/full_chip/cells.csv.gz", "rt") as stream:
        for i, row in enumerate(csv.DictReader(stream)):
            if i != int(row["row_id"]) or row["cell_id"] != f"90-{i:06d}":
                raise ValueError(f"Row mapping disagreement at {i}")
            key = geo["key"][i]
            if (
                row["cell_type"],
                int(row["rotation_deg"]),
                int(row["x_reflection"]),
            ) != (type_by_key[key], angle_by_key[key], reflection_by_key[key]):
                raise ValueError(f"Native type/orientation disagreement at {i}")
            preferred[i] = idx_of[int(row["grid_x"]), int(row["grid_y"])]
            target[i] = bool(int(row["is_known_functional_change"]))
    actual_filler = ROOT / "data/full_chip/confirmed_fillers.csv"
    if actual_filler.exists():
        with actual_filler.open() as stream:
            for row in csv.DictReader(stream):
                target[int(row["cell_id"][3:])] = True
    refs = {p: {} for p in types[:2]}
    with (OUTPUT / "baseline_references.csv").open() as stream:
        keys = {name: i for i, name in enumerate(geo["keys"])}
        for row in csv.DictReader(stream):
            refs[row["policy"]][keys[row["orientation_key"]]] = int(row["cell_id"][3:])
    codes = np.full((2, n), -1, np.int8)
    selected_tile = np.full(n, -1, np.int16)
    nviews = np.zeros(n, np.uint8)
    observed = collections.Counter()
    observed_ref = collections.Counter()
    raw_candidates = []
    union = np.zeros((2, n), bool)
    for pos, t in idx_of.items():
        records = np.load(CACHE / f"scores/{pos[0]}_{pos[1]}.npy")
        ids, fr, on = records.T
        nviews[ids] += 1
        union[0, ids] |= fr == 1
        union[1, ids] |= on == 1
        for rid, freeze, paper in zip(
            ids[(fr == 1) | (on == 1)],
            fr[(fr == 1) | (on == 1)],
            on[(fr == 1) | (on == 1)],
        ):
            raw_candidates.append((int(rid), pos, int(freeze == 1), int(paper == 1)))
        for label, field in [("frozen", fr), ("online", on)]:
            for kind, kindmask in [
                ("fill", geo["fill"][ids]),
                ("std", ~geo["fill"][ids]),
            ]:
                observed[label, kind] += int(((field == 1) & kindmask).sum())
                observed_ref[label, kind] += int(((field == 2) & kindmask).sum())
        take = (selected_tile[ids] < 0) | (preferred[ids] == t)
        ids = ids[take]
        selected_tile[ids] = t
        codes[0, ids] = fr[take]
        codes[1, ids] = on[take]
    for num, label in enumerate(types[:2]):
        codes[num, list(refs[label].values())] = 2
    ext = np.where(codes[0] == -2, codes[1], codes[0])
    leave_one_out = ext.copy()
    with (OUTPUT / "baseline_reference_checks.csv").open() as stream:
        for check in csv.DictReader(stream):
            row_id = int(check["row_id"])
            assert leave_one_out[row_id] == 2
            leave_one_out[row_id] = int(check["alarm"])
    arrays = {
        "observed_tile": selected_tile,
        "n_views": nviews,
        "tile_names": np.array(tilenames),
    }
    agg = []
    for label, code in zip(types, (*codes, ext, leave_one_out)):
        valid = (code == 0) | (code == 1)
        arrays[label + "_alarm"] = np.where(valid, code, np.nan).astype(np.float32)
        arrays[label + "_status"] = np.where(valid, 0, code).astype(np.int8)
        for kind, is_cell in [("functional", ~geo["fill"]), ("filler", geo["fill"])]:
            out = dict(
                policy=label,
                cell_kind=kind,
                total=int(is_cell.sum()),
                scored=int((is_cell & valid).sum()),
                no_native_roi=int((is_cell & (code == -1)).sum()),
                no_template=int((is_cell & (code == -2)).sum()),
                reference_only=int((is_cell & (code == 2)).sum()),
                alarms=int((is_cell & (code == 1)).sum()),
            )
            if kind == "functional" or int(target[geo["fill"]].sum()) == 4:
                out.update(
                    known=int((is_cell & target).sum()),
                    tp=int((is_cell & target & (code == 1)).sum()),
                    fp=int((is_cell & ~target & (code == 1)).sum()),
                    known_scored=int((is_cell & target & valid).sum()),
                )
            agg.append(out)
    unique_all = []
    candidates_draft = OUTPUT / f"baseline_candidates_all_views.tmp-{os.getpid()}.csv"
    with candidates_draft.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "cell_id",
                "type",
                "cell_kind",
                "grid_x",
                "grid_y",
                "frozen_alarm",
                "online_alarm",
                "chosen_native_tile",
                "known_change",
            ]
        )
        for rid, pos, fr, on in sorted(raw_candidates):
            kind = "filler" if geo["fill"][rid] else "functional"
            known = (
                int(target[rid])
                if kind == "functional" or int(target[geo["fill"]].sum()) == 4
                else ""
            )
            writer.writerow(
                [
                    f"90-{rid:06d}",
                    geo["keys"][geo["key"][rid]].split('"')[1],
                    kind,
                    *pos,
                    fr,
                    on,
                    int(idx_of[pos] == selected_tile[rid]),
                    known,
                ]
            )
    candidates_draft.replace(OUTPUT / "baseline_candidates_all_views.csv")
    for i, policy in enumerate(("frozen", "online")):
        for kind, is_kind in [("functional", ~geo["fill"]), ("filler", geo["fill"])]:
            hit = union[i] & is_kind
            item = dict(policy=policy, cell_kind=kind, unique_candidates=int(hit.sum()))
            if kind == "functional" or int(target[geo["fill"]].sum()) == 4:
                item.update(tp=int((hit & target).sum()), fp=int((hit & ~target).sum()))
            unique_all.append(item)
    draft = OUTPUT / f"baseline_flags.tmp-{os.getpid()}.npz"
    np.savez_compressed(draft, **arrays)
    draft.replace(OUTPUT / "baseline_flags.npz")
    meta = {
        "source_commit": COMMIT,
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "tile_count": len(idx_of),
        "per_cell": agg,
        "all_views_unique_candidates": unique_all,
        "all_views_raw_candidates": {f"{p}_{k}": v for (p, k), v in observed.items()},
        "all_views_first_references": {
            f"{p}_{k}": v for (p, k), v in observed_ref.items()
        },
        "distinct_placements_with_multiple_native_views": int((nviews > 1).sum()),
        "local_crop_policy": "All native observations are evaluated in original tile order. For per-placement results use designated full-chip tile if the native ROI survives, otherwise first surviving view. A physical template placement is always marked reference-only in its policy.",
        "reference_policy": "Online: first observed per oriented type, original traversal starting at (10,10). Frozen: first native ROI belonging to a training row on its exact training TIFF. Extended: frozen where available else online. Leave-one-out additionally compares a reference placement to a distinct second physical placement of its oriented type, preferring a train row. Fillers use their own upstream Algorithm2, without a template.",
        "status_values": {
            "-2": "no oriented training template",
            "-1": "no native ROI",
            "0": "scored",
            "2": "reference-only",
        },
        "reproducibility": "Upstream run_90nm.py settings, original Hough lines and stateful filtering; all alarms + every 1009th ID cross-checked against Algorithm3_4.analyze_bbox. All raw filler decisions from Algorithm2. No cell-identification or HTML stage is used since neither changes detection decisions.",
    }
    summary_draft = OUTPUT / f"baseline_summary.tmp-{os.getpid()}.json"
    summary_draft.write_text(json.dumps(meta, indent=2) + "\n")
    summary_draft.replace(OUTPUT / "baseline_summary.json")
    note("Native summary", meta["per_cell"], "raw", meta["all_views_raw_candidates"])


def crosscheck_references(geo, plan, locations, banks, refs, settings):
    """Verify each primary reference against a second distinct physical placement when possible."""
    from chipsuite import Algorithm3_4

    train = training_members()
    primary = {**banks["online"], **banks["frozen"]}
    first = {}
    first_train = {}
    for pos, modes in locations.items():
        members = train.get(plan[pos][0], set())
        for row in modes.get("std", ()):
            idx = int(row[0])
            k = int(geo["key"][idx])
            selected = primary[k]
            if selected[1] == idx or k in first_train:
                continue
            loc = (pos, *map(int, row))
            first.setdefault(k, loc)
            if idx in members:
                first_train[k] = loc
    alternatives = {**first, **first_train}
    needed = collections.defaultdict(list)
    for k, loc in alternatives.items():
        needed[loc[0]].append((k, loc))
    alg = native_algorithm("std", settings)
    rows = []
    for pos, items in needed.items():
        img = cv2.imread(str(RAW / "tiles" / plan[pos][0]), cv2.IMREAD_GRAYSCALE)
        for k, alt in items:
            _, alt_id, x0, y0, x1, y1 = alt
            queryloc = primary[k]
            query = refs[queryloc][0]
            ref = img[y0:y1, x0:x1].copy()
            identifier = 'CellReference ("X", at (0, 0), rotation None, magnification None, reflection False)'
            key = alg.posinv_name(identifier)
            alg.cell_templates = {key: ref}
            alg.cell_template_count = {key: 0}
            assert queryloc[1] != alt_id
            flag, _ = Algorithm3_4.analyze_bbox(alg, query, identifier)
            rows.append(
                (
                    queryloc[1],
                    geo["keys"][k],
                    plan[queryloc[0]][0],
                    alt_id,
                    plan[pos][0],
                    int(k in first_train),
                    int(flag),
                )
            )
    with (OUTPUT / "baseline_reference_checks.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "row_id",
                "orientation_key",
                "query_tile",
                "alternate_row_id",
                "alternate_tile",
                "alternate_from_train",
                "alarm",
            ]
        )
        writer.writerows(sorted(rows))
    note(
        "Verified",
        len(rows),
        "reference placements against a distinct second instance;",
        len(primary) - len(rows),
        "oriented types with only one accessible placement",
    )


def audit(geo, st, plan, workers):
    """Independently replay score caches with final references; verify ordered-prefix invariance."""
    import hashlib
    import re
    import tempfile
    from pathlib import Path

    locs = rois(geo, st, plan)
    all_pos = list(locs)
    banks = template_locations(geo, plan, locs)
    settings = read_settings()
    observed = {}
    for path in (CACHE / "prefix.log", CACHE / "driver.log"):
        if path.exists():
            recorded = re.findall(
                r"Available ROI fields (\d+) native observations \d+\nTraining templates (\d+) full scan templates (\d+)",
                path.read_text(),
            )
            for n, fr, on in recorded:
                observed[int(n)] = (int(fr), int(on))
    boundaries = sorted({*observed, len(locs)})
    if len(boundaries) == 1:
        boundaries = sorted(
            {len(locs) // 4, len(locs) // 2, 3 * len(locs) // 4, len(locs)}
        )
    records = []
    starts = [0] + boundaries[:-1]
    to_test = set()
    for start, n in zip(starts, boundaries):
        sub = {p: locs[p] for p in all_pos[:n]}
        earlier = template_locations(geo, plan, sub)
        counts = tuple(len(earlier[label]) for label in ("frozen", "online"))
        if n in observed and observed[n] != counts:
            raise AssertionError(
                f"Prefix {n}: actual scoring log {observed[n]} differs from replay {counts}"
            )
        for label, bank in earlier.items():
            if any(loc != banks[label][k] for k, loc in bank.items()):
                raise AssertionError(f"Template changed after prefix {n}, {label}")
            digest = hashlib.sha256(
                json.dumps(sorted(bank.items())).encode()
            ).hexdigest()
            records.append(
                dict(
                    fields=n,
                    policy=label,
                    aligned_references=len(bank),
                    sha256=digest,
                    original_counts_recorded=n in observed,
                )
            )
        to_test.update({start, (start + n) // 2, n - 1})
    refs = extract_refs(banks, plan, native_algorithm("std", settings))
    checked = []
    with tempfile.TemporaryDirectory(dir=CACHE) as scratch:
        folder = Path(scratch)
        data = (geo, plan, locs, banks, refs, settings, folder)
        selected = [all_pos[i] for i in sorted(to_test)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(functools.partial(score_tile, data=data), selected))
        for pos in selected:
            name = f"{pos[0]}_{pos[1]}.npy"
            fresh = np.load(folder / name)
            saved = np.load(CACHE / "scores" / name)
            if not np.array_equal(fresh, saved):
                raise AssertionError(
                    f"Cached decisions at {pos} differ from full-bank replay"
                )
            checked.append(
                dict(
                    grid=pos,
                    cell_views=len(saved),
                    functional_decisions=int((~geo["fill"][saved[:, 0]]).sum()),
                    filler_decisions=int(geo["fill"][saved[:, 0]].sum()),
                )
            )
    summary = dict(
        ordered_prefix_references=records,
        independently_recomputed_fields=checked,
        verified_cell_views=sum(row["cell_views"] for row in checked),
    )
    target = OUTPUT / "baseline_reference_audit.json"
    target.write_text(json.dumps(summary, indent=2) + "\n")
    note(
        "All cached flags match complete re-evaluation at",
        len(checked),
        "fields /",
        summary["verified_cell_views"],
        "cell views",
    )
