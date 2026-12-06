"""One-class YOLO11n contact pilot on real, native ChipSuite ROIs.

Prepare with the ChipSuite Python 3.10 environment used by scripts/uo_resolution.py:
    python scripts/uo_yolo_pilot.py prepare --work /tmp/sem-uo-yolo
Train and evaluate in a separate Ultralytics 8.3.200 environment:
    python scripts/uo_yolo_pilot.py train --work /tmp/sem-uo-yolo --weights /tmp/sem-yolo11n.pt
    python scripts/uo_yolo_pilot.py evaluate --work /tmp/sem-uo-yolo
For cell-pair scoring using the shipped checkpoint and the calibrated threshold:
    python scripts/uo_yolo_pilot.py cards --device cpu
Use --device mps on Apple Silicon. The public initialization is yolo11n.pt from
https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt .
Environment used for training and evaluation: ultralytics==8.3.200,
torch==2.15.0, torchvision==0.29.2. The saved model is ready for inference.
"""

import argparse
from collections import Counter, defaultdict
import contextlib
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/uo_study"
MODEL = ROOT / "models/uo_study/yolo11n_contacts.pt"
REFERENCE = 221972  # previously frozen, training-only reference for UO R180
CASE = 330522
SEED = 2609
IMAGE_SIZE = 256
EPOCHS = 12
START_HASH = "0ebbc80d4a7680d14987a577cd21342b65ecfd94632bd9a8da63ae6417644ee1"


def prepare(work):
    from full_chipsuite import RAW, geometry, grid, inventory, read_settings, upstream
    from full_chipsuite_score import native_algorithm, rois

    rng = np.random.default_rng(SEED)
    by_tile = defaultdict(list)
    with np.load(ROOT / "results/full_chip/baseline_flags.npz") as archive:
        scorable = np.isfinite(archive["frozen_alarm"])
        obs = archive["observed_tile"]
        names = archive["tile_names"]
    train_tiles = set()
    fresh, preferred, pool = [], [], []
    with gzip.open(ROOT / "data/full_chip/cells.csv.gz", "rt") as source:
        for r in csv.DictReader(source):
            i = int(r["row_id"])
            if r["split"] == "train":
                train_tiles.add((int(r["grid_x"]), int(r["grid_y"])))
            if (
                r["is_filler"] == "1"
                or r["mosaic_crop"] == "1"
                or (not scorable[i] and i != REFERENCE)
                or names[obs[i]] != r["tile"]
            ):
                continue
            uo = (r["cell_type"], r["orientation"]) == ("UO", "R180")
            if r["fresh"] == "1" and uo:
                fresh.append(r)
            if r["split"] == "train" and r["is_known_functional_change"] == "0":
                if uo:
                    preferred.append(r)
                elif 180 <= int(r["y1"]) - int(r["y0"]) <= 300:
                    pool.append(r)
    train = preferred + [
        pool[j] for j in rng.choice(len(pool), 144 - len(preferred), replace=False)
    ]
    for r in train:
        by_tile[r["tile"]].append((r, "train"))
    # Training/calibration/test fields have a one-field separation, including diagonal
    # neighbors; the overlap between adjacent raw SEM fields is thus excluded.
    for r in fresh:
        x, y = int(r["grid_x"]), int(r["grid_y"])
        if any(max(abs(x - tx), abs(y - ty)) <= 1 for tx, ty in train_tiles):
            continue
        if x <= 35 and r["is_known_functional_change"] == "0":
            by_tile[r["tile"]].append((r, "val"))
        if x >= 37:
            by_tile[r["tile"]].append((r, "test"))
    for s in ("train", "val", "test"):
        for folder in ("images", "labels"):
            (work / folder / s).mkdir(parents=True, exist_ok=True)
    by_id = {}
    upstream()
    alg = native_algorithm("std", read_settings())
    with open(os.devnull, "w") as quiet, contextlib.redirect_stdout(quiet):
        geo, stitching = geometry(), grid()
        plan = inventory(geo, stitching)
        locations = rois(geo, stitching, plan, partial=True)
    for pos, items in locations.items():
        tile = plan[pos][0]
        if tile not in by_tile:
            continue
        image = cv2.imread(str(RAW / "tiles" / tile), cv2.IMREAD_GRAYSCALE)
        wanted = {int(r["row_id"]): (r, split) for r, split in by_tile[tile]}
        for i, x, y, x1, y1 in items.get("std", ()):
            if int(i) not in wanted:
                continue
            r, split = wanted[int(i)]
            crop = image[y:y1, x:x1]
            centers = alg.via_images(crop)[2]
            h, w = crop.shape
            # Fixed 16-native-pixel boxes supervise center localization; there is
            # no independent annotation for the physical boundary of a contact.
            boxes = []
            for cx, cy in centers:
                left, top = max(0, cx - 8), max(0, cy - 8)
                right, bottom = min(w, cx + 8), min(h, cy + 8)
                boxes.append(
                    f"0 {(left + right) / (2 * w):.8f} {(top + bottom) / (2 * h):.8f} "
                    f"{(right - left) / w:.8f} {(bottom - top) / h:.8f}\n"
                )
            name = r["cell_id"]
            if not cv2.imwrite(str(work / "images" / split / f"{name}.png"), crop):
                raise OSError(name)
            (work / "labels" / split / f"{name}.txt").write_text("".join(boxes))
            by_id[int(i)] = dict(
                cell_id=name,
                type=r["cell_type"],
                orientation=r["orientation"],
                tile=tile,
                split=split,
                change=int(r["is_known_functional_change"]),
                box=list(map(int, (x, y, x1, y1))),
                centers=[[float(xx), float(yy)] for xx, yy in centers],
            )
    assert by_id[REFERENCE]["split"] == "train" and by_id[CASE]["split"] == "test"
    assert len(by_id) == sum(map(len, by_tile.values()))
    inventory_rows = sorted(by_id.values(), key=lambda row: row["cell_id"])
    (work / "manifest.json").write_text(json.dumps(inventory_rows))
    for split in ("train", "val", "test"):
        paths = [
            str((work / "images" / split / (row["cell_id"] + ".png")).resolve())
            for row in inventory_rows
            if row["split"] == split
        ]
        (work / f"{split}.txt").write_text("\n".join(paths) + "\n")
    (work / "data.yaml").write_text(
        f"path: {work.resolve()}\ntrain: train.txt\nval: val.txt\ntest: test.txt\nnames: [contact]\n"
    )
    print(Counter(r["split"] for r in inventory_rows), flush=True)


def train(work, weights, device):
    import torch
    from ultralytics import YOLO, settings

    settings.update(
        {
            key: False
            for key in (
                "sync",
                "hub",
                "wandb",
                "clearml",
                "comet",
                "mlflow",
                "neptune",
                "raytune",
                "tensorboard",
            )
        }
    )
    if hashlib.sha256(weights.read_bytes()).hexdigest() != START_HASH:
        raise ValueError("Unexpected YOLO11n initialization")
    net = YOLO(str(weights))
    torch.set_num_threads(4)
    net.train(
        data=str(work / "data.yaml"),
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=8,
        device=device,
        workers=0,
        seed=SEED,
        deterministic=True,
        amp=False,
        project=str(work),
        name="fit",
        exist_ok=True,
        pretrained=True,
        plots=False,
        mosaic=0,
        mixup=0,
        scale=0.1,
        translate=0.05,
        fliplr=0.5,
        hsv_h=0,
        hsv_s=0,
        hsv_v=0.10,
        optimizer="AdamW",
        lr0=0.002,
        warmup_epochs=1.0,
        verbose=False,
        save=True,
    )
    MODEL.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(net.trainer.best, MODEL)


def match_one_image(predicted, pseudo, radius=4.0):
    """Maximize number of valid one-to-one pairs before minimizing their distance."""
    from scipy.optimize import linear_sum_assignment
    from scipy.spatial.distance import cdist

    distances = cdist(predicted, pseudo)
    if distances.size:
        rows, cols = linear_sum_assignment(
            np.where(distances <= radius, distances, 1e5)
        )
        matched = int(np.sum(distances[rows, cols] <= radius))
    else:
        matched = 0
    return np.array([matched, len(predicted) - matched, len(pseudo) - matched])


def contact_metrics(rows, detections, confidence):
    counts = np.zeros(3, dtype=int)
    for row in rows:
        xy, scores = detections[row["cell_id"]]
        counts += match_one_image(
            xy[scores >= confidence], np.asarray(row["centers"]).reshape(-1, 2)
        )
    t, f, n = map(int, counts)
    return dict(
        matched=t,
        extra=f,
        missed=n,
        precision=t / max(t + f, 1),
        recall=t / max(t + n, 1),
        f1=2 * t / max(2 * t + f + n, 1),
    )


def geometry_score(query, ref):
    """Symmetric clipped RMS of nearest-contact distances in native pixels."""
    if len(query) == 0 or len(ref) == 0:
        return 12.0, np.zeros(2)
    offsets = query[:, None, :] - ref[None, :, :]
    shifts = offsets.reshape(-1, 2)
    shifts = np.concatenate(
        [np.zeros((1, 2)), shifts[np.linalg.norm(shifts, axis=1) <= 25]]
    )

    def loss(shift):
        d2 = ((offsets - shift) ** 2).sum(axis=-1)
        nearest = np.concatenate((d2.min(axis=0), d2.min(axis=1)))
        return np.minimum(nearest, 12**2).mean()

    shift = min(shifts, key=loss)
    # Refine the translation using reciprocal nearest-neighbor correspondences.
    dist2 = ((offsets - shift) ** 2).sum(axis=-1)
    closest = dist2.argmin(axis=1)
    reciprocal = dist2.argmin(axis=0)[closest] == np.arange(len(query))
    keep = reciprocal & (dist2[np.arange(len(query)), closest] <= 12**2)
    if keep.any():
        mean_shift = (query[keep] - ref[closest[keep]]).mean(axis=0)
        if np.linalg.norm(mean_shift) <= 25 and loss(mean_shift) < loss(shift):
            shift = mean_shift
    return float(loss(shift) ** 0.5), shift


def plot_case(work, rows, detections, chosen, shift):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lookup = {int(r["cell_id"][3:]): r for r in rows}
    fig, axes = plt.subplots(1, 3, figsize=(9.4, 4.7), constrained_layout=True)
    for ax, i, title in zip(
        axes[:2], (REFERENCE, CASE), ("Обучающий эталон UO", "Проверяемая UO")
    ):
        row = lookup[i]
        gray = cv2.imread(
            str(work / "images" / row["split"] / (row["cell_id"] + ".png")), 0
        )
        ax.imshow(gray, cmap="gray", vmin=0, vmax=255)
        xy, conf = detections[row["cell_id"]]
        x, y = xy[conf >= chosen].T
        ax.scatter(x, y, s=60, facecolors="none", edgecolors="#13cdec", linewidths=1.1)
        ax.set_title(title + "\n" + row["cell_id"], fontsize=11)
        ax.axis("off")
    ax = axes[2]
    for i, marker, color, label in (
        (REFERENCE, "o", "#ed8e10", "Эталон"),
        (CASE, "+", "#2162bd", "Проверяемая"),
    ):
        xy, conf = detections[lookup[i]["cell_id"]]
        points = xy[conf >= chosen] + (shift if i == REFERENCE else 0)
        if marker == "o":
            ax.scatter(
                *points.T,
                marker=marker,
                s=48,
                facecolors="none",
                edgecolors=color,
                label=label,
            )
        else:
            ax.scatter(*points.T, marker=marker, s=38, color=color, label=label)
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_title("Центры контактов\nпосле совмещения", fontsize=11)
    ax.set_xlabel("Пиксели SEM")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, fontsize=8)
    fig.savefig(OUT / "yolo_example.png", dpi=170)
    plt.close(fig)


def predict_centers(model, images, device):
    predictions = model.predict(
        images,
        imgsz=IMAGE_SIZE,
        rect=False,
        conf=0.009,
        iou=0.5,
        max_det=120,
        device=device,
        verbose=False,
    )
    return [
        (p.boxes.xywh[:, :2].cpu().numpy(), p.boxes.conf.cpu().numpy())
        for p in predictions
    ]


def evaluate(work, device):
    import platform
    import torch
    import torchvision
    import ultralytics
    from ultralytics import YOLO
    from scipy import __version__ as scipy_version

    rows = json.loads((work / "manifest.json").read_text())
    val = [r for r in rows if r["split"] == "val"]
    test = [r for r in rows if r["split"] == "test"]
    normal = [r for r in test if not r["change"]]
    cases = [r for r in test if r["change"]]
    ref = next(r for r in rows if int(r["cell_id"][3:]) == REFERENCE)
    model = YOLO(str(MODEL))
    torch.set_num_threads(4)
    torch.manual_seed(SEED)

    def predict(group):
        detections = {}
        # Identical square padding for every image, independent of other test rows.
        for start in range(0, len(group), 8):
            batch = group[start : start + 8]
            paths = [
                str(work / "images" / r["split"] / (r["cell_id"] + ".png"))
                for r in batch
            ]
            for r, prediction in zip(batch, predict_centers(model, paths, device)):
                detections[r["cell_id"]] = prediction
        return detections

    detections = predict(val + [ref])
    candidates = [0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.7, 0.85]
    tuning = [(c, contact_metrics(val, detections, c)) for c in candidates]
    best, _ = max(tuning, key=lambda a: (a[1]["f1"], a[0]))

    def predicted(r):
        centers, scores = detections[r["cell_id"]]
        return centers[scores >= best]

    ref_xy = predicted(ref)
    if not len(ref_xy):
        raise ValueError(
            "No above-threshold contact on reference, geometric validation unavailable"
        )

    def score(r):
        xy = predicted(r)
        distance, shift = geometry_score(xy, ref_xy)
        return dict(
            cell_id=r["cell_id"],
            split=r["split"],
            type=r["type"],
            orientation=r["orientation"],
            known_change=r["change"],
            tile=r["tile"],
            n_pseudo=len(r["centers"]),
            n_yolo=len(xy),
            geometry_px=distance,
            shift_x=float(shift[0]),
            shift_y=float(shift[1]),
        )

    calibration = [score(r) for r in val]
    threshold = max(r["geometry_px"] for r in calibration)
    # The only stage that accesses test predictions. Operating parameters are now frozen.
    detections.update(predict(test))
    test_result = [score(r) for r in test]
    records = calibration + test_result
    for r in records:
        r["flag"] = int(r["geometry_px"] > threshold)
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "yolo_geometry.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    tp = sum(r["flag"] for r in test_result if r["known_change"])
    fp = sum(r["flag"] for r in test_result if not r["known_change"])
    counts = {s: [r for r in rows if r["split"] == s] for s in ["train", "val", "test"]}
    case_record = next(r for r in test_result if int(r["cell_id"][3:]) == CASE)
    normal_scores = [r["geometry_px"] for r in test_result if not r["known_change"]]
    result = dict(
        model="Ultralytics YOLO11n detect, one contact class, pretrained COCO",
        device=device,
        dataset="Real ChipSuite 90 nm native SEM, original Algorithm 3.4 ROIs before resampling",
        source_commit="323f2b565e3bc168e266d7593d0f3fc6f6990afe",
        config=dict(
            seed=SEED,
            letterbox_px=IMAGE_SIZE,
            epochs=EPOCHS,
            batch=8,
            workers=0,
            best_checkpoint="Ultralytics detection fitness on nominal validation fields",
            weight_source="https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11n.pt",
            weight_sha256=START_HASH,
            model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),
        ),
        versions=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            torchvision=torchvision.__version__,
            ultralytics=ultralytics.__version__,
            scipy=scipy_version,
            opencv_inference=cv2.__version__,
            numpy_inference=np.__version__,
            pseudo_python="3.10",
            pseudo_numpy="1.23.0",
            pseudo_opencv="4.6.0",
        ),
        labels="ChipSuite-generated centers, fixed 16x16 native-pixel pseudo boxes; tested agreement with this teacher, no independent manual contact truth",
        scope="One already studied functional mismatch. Does not evaluate six cases or whole-chip false alarms.",
        samples={
            s: dict(
                crops=len(group),
                tiles=len(set(r["tile"] for r in group)),
                types=len(set(r["type"] for r in group)),
                pseudo_centers=sum(len(r["centers"]) for r in group),
                known_changes=sum(r["change"] for r in group),
            )
            for s, group in counts.items()
        },
        split="Training ordinary cells of multiple types from old train fields; fresh nominal UO R180 in grid columns <=35 for validation; fresh UO R180 in columns >=37 for test. No neighboring training fields in val/test (Chebyshev distance >1).",
        detection_metric="One-to-one matching of predicted and pseudo centers at <=4 native pixels; confidence picked on validation F1, tie to higher cutoff",
        confidence_grid=[dict(confidence=c, **metrics) for c, metrics in tuning],
        confidence=best,
        contacts_validation=contact_metrics(val, detections, best),
        contacts_test_ordinary=contact_metrics(normal, detections, best),
        contacts_test_mismatch=contact_metrics(cases, detections, best),
        reference=ref["cell_id"],
        reference_contacts_yolo=len(ref_xy),
        geometry_metric="Translation candidates from all within-25 px pair offsets or zero; one reciprocal-neighbor refinement. RMS of two pooled directions of nearest-center distances with each distance clipped at 12 native pixels.",
        geometry_threshold_policy="Strictly greater than maximum on ordinary validation UO R180",
        geometry_threshold_px=threshold,
        test_normal_min_px=min(normal_scores),
        test_normal_max_px=max(normal_scores),
        test_normal_median_px=float(np.median(normal_scores)),
        test_case=case_record,
        test_geometry=dict(TP=tp, FP=fp, TN=len(normal) - fp, FN=len(cases) - tp),
    )
    (OUT / "yolo_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    with (OUT / "yolo_manifest.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "cell_id",
                "split",
                "type",
                "orientation",
                "tile",
                "x0",
                "y0",
                "x1",
                "y1",
                "known_change",
                "pseudo_contacts_xy",
                "yolo_centers_at_selected_confidence_xy",
            ]
        )
        for r in rows:
            xy = (
                np.round(predicted(r).astype(float), 2).tolist()
                if r["cell_id"] in detections
                else None
            )
            writer.writerow(
                [
                    r["cell_id"],
                    r["split"],
                    r["type"],
                    r["orientation"],
                    r["tile"],
                    *r["box"],
                    r["change"],
                    json.dumps(r["centers"]),
                    json.dumps(xy),
                ]
            )
    curve = work / "fit/results.csv"
    if curve.is_file():
        shutil.copyfile(curve, OUT / "yolo_train_curve.csv")
    plot_case(
        work,
        rows,
        detections,
        best,
        np.array([case_record["shift_x"], case_record["shift_y"]]),
    )
    print(
        json.dumps(
            {
                k: result[k]
                for k in (
                    "confidence",
                    "contacts_test_ordinary",
                    "geometry_threshold_px",
                    "test_case",
                    "test_geometry",
                )
            },
            indent=2,
        )
    )


def score_cards(device):
    """Apply the already frozen UO pilot to the blinded comparison's native ROIs."""
    from ultralytics import YOLO
    import torch

    torch.set_num_threads(4)
    cfg = json.loads((OUT / "yolo_summary.json").read_text())
    if hashlib.sha256(MODEL.read_bytes()).hexdigest() != cfg["config"]["model_sha256"]:
        raise ValueError("Detector weights differ from calibration")
    cutoff = cfg["confidence"]
    threshold = cfg["geometry_threshold_px"]
    with (OUT / "vlm_key.csv").open() as source:
        cards = list(csv.DictReader(source))
    by_tile = defaultdict(set)
    for row in cards:
        for role in ("query", "reference"):
            box = tuple(map(int, row[role + "_box_xyxy"].split()))
            by_tile[row[role + "_tile"]].add(box)
    model = YOLO(str(MODEL))
    points = {}
    for tile, boxes in by_tile.items():
        gray = cv2.imread(str(ROOT / "data/raw/tiles" / tile), cv2.IMREAD_GRAYSCALE)
        boxes = sorted(boxes)
        for start in range(0, len(boxes), 8):
            batch = boxes[start : start + 8]
            images = [
                cv2.cvtColor(gray[y:y1, x:x1], cv2.COLOR_GRAY2BGR)
                for x, y, x1, y1 in batch
            ]
            for box, (xy, conf) in zip(batch, predict_centers(model, images, device)):
                points[tile, box] = xy[conf >= cutoff]
    scored = []
    for row in cards:
        query, ref = [
            points[row[r + "_tile"], tuple(map(int, row[r + "_box_xyxy"].split()))]
            for r in ("query", "reference")
        ]
        distance, shift = geometry_score(query, ref)
        scored.append(
            dict(
                pair=row["pair"],
                cell_id=row["cell_id"],
                type=row["expected_gds_type"],
                orientation=row["orientation"],
                frozen_reference_id=row["frozen_reference_id"],
                known_change=int(row["published_change"]),
                query_contacts=len(query),
                reference_contacts=len(ref),
                geometry_px=distance,
                shift_x=float(shift[0]),
                shift_y=float(shift[1]),
                geometry_threshold_px=threshold,
                flag=int(distance > threshold),
            )
        )
    with (OUT / "yolo_cards.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=scored[0])
        writer.writeheader()
        writer.writerows(scored)
    confusion = {
        code: sum(r["known_change"] == truth and r["flag"] == alarm for r in scored)
        for code, truth, alarm in (
            ("TP", 1, 1),
            ("FP", 0, 1),
            ("TN", 0, 0),
            ("FN", 1, 0),
        )
    }
    with (OUT / "yolo_cards_summary.json").open("w") as stream:
        json.dump(
            dict(
                scope="Preselected 24 comparison pairs on the same die; enriched sample. Direct uncalibrated transfer of a UO R180 operating threshold to all expected types.",
                confidence=cutoff,
                geometry_threshold_px=threshold,
                **confusion,
            ),
            stream,
            indent=2,
        )
        stream.write("\n")
    print(confusion)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "train", "evaluate", "cards"))
    parser.add_argument("--work", type=Path, default=Path("/tmp/sem-uo-yolo"))
    parser.add_argument("--weights", type=Path, default=Path("/tmp/sem-yolo11n.pt"))
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.work)
    elif args.stage == "train":
        train(args.work, args.weights, args.device)
    elif args.stage == "evaluate":
        evaluate(args.work, args.device)
    else:
        score_cards(args.device)
