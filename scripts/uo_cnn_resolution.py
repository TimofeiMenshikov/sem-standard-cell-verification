"""Measure the effect of spatial detail at fixed CNN architecture on intact real SEM crops."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment import recall_threshold  # noqa: E402
from methods_neural import _predict, _train, load_predict_neural  # noqa: E402

DATA = ROOT / "data"
FULL = DATA / "full_chip"
OUT = ROOT / "results/uo_study"
CACHE = ROOT / "tmp/uo_study"
WEIGHTS = ROOT / "models/uo_study"
HW = (64, 128)
TARGET = 330522


def cohort():
    rows = pd.read_csv(FULL / "cells.csv.gz", keep_default_na=False)
    classes = json.loads(
        (ROOT / "models/pair_study/classifier/classes.json").read_text()
    )
    label = pd.Index(classes).get_indexer(rows.cell_type)
    original = pd.read_csv(DATA / "cells.csv", keep_default_na=False)
    extra = pd.read_csv(DATA / "expanded/train_extra.csv", keep_default_na=False)
    # Use the same class IDs, training example order and spatial split as the frozen expanded CNN.
    training = pd.concat([original[original.split == "train"], extra])
    tids = training.cell_id.str[3:].to_numpy(dtype=int)
    vids = original.loc[original.split == "val", "cell_id"].str[3:].to_numpy(dtype=int)
    tr, va = tids[label[tids] >= 0], vids[label[vids] >= 0]
    ev = np.flatnonzero(
        rows.fresh.eq(1) & rows.is_filler.eq(0) & rows.mosaic_crop.eq(0) & (label >= 0)
    )
    assert np.all(rows.mosaic_crop.to_numpy()[np.r_[tr, va]] == 0)
    assert rows.is_known_functional_change.iloc[ev].sum() == 6 and TARGET in ev
    return rows, classes, label, tr, va, ev


def build(rows, ids):
    CACHE.mkdir(exist_ok=True, parents=True)
    low = np.load(FULL / "images.npy", mmap_mode="r")
    hi = np.lib.format.open_memmap(
        CACHE / "detail.partial.npy", mode="w+", dtype="uint8", shape=(len(ids), *HW)
    )
    cv2.setNumThreads(1)
    meta = rows.iloc[ids].reset_index(drop=True)
    for tile, ix in meta.groupby("tile").indices.items():
        frame = cv2.imread(str(DATA / "raw/tiles" / tile), cv2.IMREAD_GRAYSCALE)
        if frame is None:
            raise OSError(tile)
        for k, r in zip(ix, meta.iloc[ix].itertuples()):
            patch = frame[r.y0 : r.y1, r.x0 : r.x1].T
            if r.rotation_deg == 180:
                patch = patch[::-1, ::-1]
            if r.x_reflection:
                patch = patch[::-1, :]
            np.testing.assert_array_equal(
                low[ids[k]], cv2.resize(patch, (64, 32), interpolation=cv2.INTER_AREA)
            )
            hi[k] = cv2.resize(patch, HW[::-1], interpolation=cv2.INTER_AREA)
    hi.flush()
    del hi
    (CACHE / "detail.partial.npy").replace(CACHE / "detail.npy")
    np.save(CACHE / "detail_ids.npy", ids)
    print(
        f"Verified the original 32x64 crop for all {len(ids):,} source images.",
        flush=True,
    )


def run(arm, root_ids, rows, classes, label, tr, va, ev, refit=True):
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True, parents=True)
    store = WEIGHTS / arm
    store.mkdir(exist_ok=True, parents=True)
    if arm == "native_detail":
        np.testing.assert_array_equal(np.load(CACHE / "detail_ids.npy"), root_ids)
        images = np.load(CACHE / "detail.npy", mmap_mode="r")
        tr_idx, va_idx, ev_idx = [
            np.searchsorted(root_ids, idx) for idx in (tr, va, ev)
        ]
    else:
        images = np.load(FULL / "images.npy", mmap_mode="r")
        tr_idx, va_idx, ev_idx = tr, va, ev
    # In the control arm _batch interpolates stored 32x64 pixels to 64x128.
    # Both networks therefore receive the same tensor shape and have identical parameter counts.
    size = len(classes)
    val_images = images[va_idx]
    if refit:
        net, history = _train(
            "cell_cnn", images[tr_idx], label[tr], val_images, label[va], 42, HW
        )
        torch.save(
            dict(
                version=1,
                architecture="cell_cnn",
                num_classes=size,
                input_hw=HW,
                weights=net.state_dict(),
                seed=42,
                **history,
            ),
            store / "cell_cnn.pt",
        )
    else:
        from methods_neural import _network

        checkpoint = torch.load(
            store / "cell_cnn.pt", map_location="cpu", weights_only=True
        )
        assert tuple(checkpoint["input_hw"]) == HW
        net = _network("cell_cnn", size)
        net.load_state_dict(checkpoint["weights"])
        history = {
            "selected_epoch": checkpoint["selected_epoch"],
            "validation_macro_nll": checkpoint["validation_macro_nll"],
        }
    val = _predict(net, val_images, size, HW)
    pairs = pd.read_csv(
        ROOT / "results/pair_study/original_val_pairs.csv.gz", keep_default_na=False
    )
    pairs_idx = pd.Index(rows.cell_id.iloc[va]).get_indexer(pairs.cell_id)
    alt = pd.Index(classes).get_indexer(pairs.counterfactual_type)
    assert pairs_idx.min() >= 0 and alt.min() >= 0
    threshold = recall_threshold(-val[pairs_idx, alt])
    risk = np.empty(len(ev), dtype=np.float64)
    predicted = np.empty(len(ev), dtype=int)
    case_top = None
    for start in range(0, len(ev), 1024):
        loc = slice(start, min(start + 1024, len(ev)))
        actual = ev[loc]
        logits = _predict(net, images[ev_idx[loc]], size, HW)
        risk[loc] = -logits[np.arange(len(actual)), label[actual]]
        predicted[loc] = logits.argmax(axis=1)
        if TARGET in actual:
            lp = logits[np.flatnonzero(actual == TARGET).item()]
            case_top = {classes[j]: float(np.exp(lp[j])) for j in np.argsort(-lp)[:5]}
    pos = rows.is_known_functional_change.iloc[ev].to_numpy(dtype=bool)
    case = np.flatnonzero(ev == TARGET).item()
    assert case_top is not None
    random_ix = np.random.default_rng(42).choice(len(ev), 32, replace=False)
    check = load_predict_neural(store, images[ev_idx[random_ix]], "cell_cnn")[
        "cell_cnn"
    ]
    np.testing.assert_allclose(
        -check[np.arange(len(random_ix)), label[ev[random_ix]]],
        risk[random_ix],
        atol=2e-5,
    )
    result = dict(
        arm=arm,
        input_hw=HW,
        training=len(tr),
        validation=len(va),
        validation_pairs=len(pairs),
        seed=42,
        selected_epoch=history["selected_epoch"],
        epochs_run=len(history["validation_macro_nll"]),
        threshold=float(threshold),
        functional_positive=int(pos.sum()),
        functional_nominal=int((~pos).sum()),
        excluded_mosaic_functional_scored=int(
            (
                rows.fresh.eq(1)
                & rows.is_filler.eq(0)
                & rows.mosaic_crop.eq(1)
                & (label >= 0)
            ).sum()
        ),
        tp=int(((risk >= threshold) & pos).sum()),
        fp=int(((risk >= threshold) & ~pos).sum()),
        type_accuracy_nominal=float((predicted[~pos] == label[ev][~pos]).mean()),
        case_risk=float(risk[case]),
        case_gds_probability=float(np.exp(-risk[case])),
        case_alarm=bool(risk[case] >= threshold),
        case_top=case_top,
    )
    np.savez_compressed(
        OUT / f"cnn_{arm}.npz", row_id=ev, risk=risk, predicted=predicted
    )
    (OUT / f"cnn_{arm}.json").write_text(json.dumps(result, indent=2) + "\n")
    (store / "classes.json").write_text(json.dumps(classes, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


def compare_inputs(root_ids, rows, classes, labels, ev):
    """Swap only the case/control input, holding trained weights and threshold fixed."""
    torch.set_num_threads(3)
    test_ids = ev[
        (rows.cell_type.to_numpy()[ev] == "UO")
        | rows.is_known_functional_change.to_numpy(dtype=bool)[ev]
    ]
    np.testing.assert_array_equal(np.load(CACHE / "detail_ids.npy"), root_ids)
    detail = np.load(CACHE / "detail.npy", mmap_mode="r")
    coarse = np.load(FULL / "images.npy", mmap_mode="r")
    arms = {
        "upsampled_control": coarse[test_ids],
        "native_detail": detail[np.searchsorted(root_ids, test_ids)],
    }
    records = []
    positive = rows.is_known_functional_change.to_numpy(dtype=bool)[test_ids]
    target = np.flatnonzero(test_ids == TARGET).item()
    for training in arms:
        threshold = json.loads((OUT / f"cnn_{training}.json").read_text())["threshold"]
        for source, pixels in arms.items():
            lp = load_predict_neural(WEIGHTS / training, pixels, "cell_cnn")["cell_cnn"]
            risk = -lp[np.arange(len(test_ids)), labels[test_ids]]
            if source == training:
                with np.load(OUT / f"cnn_{training}.npz") as saved:
                    old = saved["risk"][np.searchsorted(saved["row_id"], test_ids)]
                np.testing.assert_allclose(risk, old, rtol=2e-5, atol=2e-5)
            records.append(
                dict(
                    training=training,
                    test_input=source,
                    matched_domain=source == training,
                    threshold=threshold,
                    case_risk=float(risk[target]),
                    case_expected_p=float(np.exp(-risk[target])),
                    case_predicted=classes[lp[target].argmax()],
                    case_alarm=int(risk[target] >= threshold),
                    all_six_detected=int(((risk >= threshold) & positive).sum()),
                    ordinary_UO=int((~positive).sum()),
                    ordinary_UO_alerts=int(((risk >= threshold) & ~positive).sum()),
                )
            )
    pd.DataFrame(records).to_csv(OUT / "cnn_input_swap.csv", index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "arm", choices=["build", "native_detail", "upsampled_control", "compare-inputs"]
    )
    p.add_argument("--score-only", action="store_true")
    args = p.parse_args()
    args_all = cohort()
    ids = np.unique(np.concatenate(args_all[-3:]))
    if args.arm == "build":
        build(args_all[0], ids)
    elif args.arm == "compare-inputs":
        rows, names, labels, _, _, ev = args_all
        compare_inputs(ids, rows, names, labels, ev)
    else:
        run(args.arm, ids, *args_all, refit=not args.score_only)
