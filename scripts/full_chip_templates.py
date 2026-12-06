"""Score the project type of each cell using the original 32x64 image baselines."""

import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment import prepare
from methods_classical import _unit_rows, fit_image_templates


def main():
    cv2.setNumThreads(1)
    data = ROOT / "data/full_chip"
    if not (data / "complete.ready").exists():
        raise SystemExit("Full-chip SEM extraction must finish before template scoring")
    rows = pd.read_csv(ROOT / "data/cells.csv", keep_default_na=False)
    classes, _, labels = prepare(rows)
    train = np.flatnonzero(rows.split.eq("train") & (labels >= 0))
    with np.load(ROOT / "data/cells.npz") as file, threadpool_limits(limits=2):
        means, padded = fit_image_templates(file["images"][train], labels[train], len(classes))
    out = ROOT / "results/full_chip"
    rows = pd.read_csv(data / "cells.csv.gz", usecols=["row_id","cell_type"], keep_default_na=False)
    images = np.load(data / "images.npy", mmap_mode="r")
    if not np.array_equal(rows.row_id, np.arange(len(images))):
        raise ValueError("GDS metadata and image array differ in length or order")
    labels = pd.Index(classes).get_indexer(rows.cell_type)
    zncc = np.full(len(rows), np.nan)
    shift = np.full(len(rows), np.nan)
    ids = np.flatnonzero(labels >= 0)
    for batch in np.array_split(ids, (len(ids)+511)//512):
        values = images[batch]
        kinds = labels[batch]
        zncc[batch] = -np.einsum("ij,ij->i", _unit_rows(values, center=True), means[kinds])
        for idx, k, cell in zip(batch, kinds, values):
            smooth = cv2.GaussianBlur(cell, (5, 5), 0)
            mismatch = cv2.matchTemplate(padded[k], smooth, cv2.TM_SQDIFF_NORMED).min()
            shift[idx] = -(np.float32(1) - mismatch)

    scores = {"template_zncc": zncc, "template_sqdiff_shift": shift}
    old = pd.read_csv(ROOT / "results/confirmed_scores.csv")
    gds_id = old.cell_id.str[3:].to_numpy(dtype=int)
    thresholds = pd.read_csv(ROOT / "results/comparison.csv").set_index("method").threshold_val
    for name, risk in scores.items():
        np.testing.assert_allclose(risk[gds_id], old[name], atol=2e-6, rtol=2e-6)
        np.testing.assert_array_equal(risk[gds_id] >= thresholds[name], old[name] >= thresholds[name])
    np.savez_compressed(out / "template_scores.npz", **scores)
    print(f"Scored {len(ids)} physical cells. Both template baselines reproduced the external controls.")


if __name__ == "__main__":
    main()
