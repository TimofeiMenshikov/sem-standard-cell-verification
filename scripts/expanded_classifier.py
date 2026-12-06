"""Refit the original multiclass CNN on all training fields of the expanded SEM study."""
import argparse
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from detector import read_cells
from experiment import MIN_TRAIN
from methods_neural import _predict, _train, load_predict_neural


def read_extra(folder):
    with np.load(folder / "train_extra.npz", allow_pickle=False) as archive:
        images = archive["images"]
    rows = pd.read_csv(folder / "train_extra.csv", keep_default_na=False,
                       dtype={"cell_id": str, "cell_type": str})
    if not np.array_equal(rows.row_id, np.arange(len(images))) or rows.cell_id.duplicated().any():
        raise ValueError("Expanded training cells and image indices are inconsistent.")
    if images.shape[1:] != (32, 64) or images.dtype != np.uint8 or not len(images):
        raise ValueError("Expected expanded uint8 32×64 SEM crops.")
    if not rows.split.eq("train").all():
        raise ValueError("Additional fields must contain training rows only.")
    if rows.cell_type.eq("").any() or rows.cell_id.eq("").any():
        raise ValueError("Expanded training set has an empty cell ID or type.")
    return images, rows


def fit(data_dir, extra_dir, model_dir, score_file, seed):
    images, base = read_cells(data_dir)
    extra_images, extra = read_extra(extra_dir)
    external_images, external = read_cells(data_dir, "external_")
    if set(extra.tile) & (set(base.tile) | set(external.tile)):
        raise ValueError("An added training tile overlaps an old or external tile.")
    if set(extra.cell_id) & (set(base.cell_id) | set(external.cell_id)):
        raise ValueError("An added training cell is present in an old or external tile.")

    old_train = base.split.eq("train").to_numpy()
    train_images = np.concatenate((images[old_train], extra_images))
    train_rows = pd.concat((base.loc[old_train], extra), ignore_index=True)
    del extra_images
    counts = train_rows.cell_type.value_counts()
    classes = sorted(counts[counts >= MIN_TRAIN].index)
    mapping = pd.Index(classes)
    labels = mapping.get_indexer(train_rows.cell_type)
    val_rows = base[base.split == "val"]
    test_rows = base[base.split == "test"]
    val_labels = mapping.get_indexer(val_rows.cell_type)
    if not (val_labels >= 0).any():
        raise ValueError("No validation rows for supported classes.")

    # Keep test/external rows in their original CSV order, including types outside the vocabulary.
    portions = {"val": (images[val_rows.row_id], val_rows), "test": (images[test_rows.row_id], test_rows),
                "external": (external_images, external)}
    known = labels >= 0
    vk = val_labels >= 0
    print(f"Training original CNN on {known.sum():,} eligible crops, {len(classes)} classes; "
          f"{int(vk.sum()):,} validation crops for early stopping.", flush=True)
    torch.set_num_threads(3)
    with torch.random.fork_rng(devices=[]), threadpool_limits(limits=3):
        model, history = _train("cell_cnn", train_images[known], labels[known],
                                portions["val"][0][vk], val_labels[vk], seed)
    model_dir.mkdir(parents=True, exist_ok=True)
    score_file.parent.mkdir(parents=True, exist_ok=True)
    train_label_counts = {k: int(counts[k]) for k in classes}
    details = {"seed": seed, "architecture": "cell_cnn", "min_train": MIN_TRAIN,
               "base_train_rows": int(old_train.sum()), "extra_train_rows": len(extra),
               "eligible_train_rows": int(known.sum()), "train_tiles": int(train_rows.tile.nunique()),
               "train_rows_by_class": train_label_counts, "val_early_stopping_rows": int(vk.sum()),
               "max_training_draws_per_epoch": 48 * 96, **history}
    # Reconstruct the training row draws of _train through the SELECTED checkpoint.
    # This documents the effective coverage under its original fixed optimizer-step budget.
    train_positions = np.flatnonzero(known)
    seen = np.zeros(len(train_positions), dtype=bool)
    draw_rng = np.random.default_rng(seed)
    per_epoch = min(len(seen), 48 * min(96, max(8, len(seen) // 4)))
    for _ in range(history["selected_epoch"]):
        seen[draw_rng.permutation(len(seen))[:per_epoch]] = True
    seen_positions = train_positions[seen]
    epochs_run = len(history["validation_macro_nll"])
    batch_size = min(96, max(8, len(seen) // 4))
    steps = (per_epoch + batch_size - 1) // batch_size
    details.update({"total_training_rows": len(train_rows), "epochs_run": epochs_run,
                    "draws_per_epoch": per_epoch, "steps_per_epoch": steps,
                    "optimizer_steps_to_selected_checkpoint": steps * history["selected_epoch"],
                    "optimizer_steps_entire_run": steps * epochs_run,
                    "unique_train_rows_drawn_to_selected_epoch": int(seen.sum()),
                    "unique_extra_rows_drawn_to_selected_epoch": int((seen_positions >= old_train.sum()).sum()),
                    "classes_drawn_to_selected_epoch": int(train_rows.iloc[seen_positions].cell_type.nunique())})
    for _ in range(history["selected_epoch"], epochs_run):
        seen[draw_rng.permutation(len(seen))[:per_epoch]] = True
    details["unique_train_rows_drawn_entire_run"] = int(seen.sum())
    checkpoint = {"version": 1, "architecture": "cell_cnn", "num_classes": len(classes),
                  "weights": model.state_dict(), "seed": seed, **history}
    with tempfile.TemporaryDirectory(dir=model_dir) as work:
        work = Path(work)
        torch.save(checkpoint, work / "cell_cnn.pt")
        (work / "classes.json").write_text(json.dumps(classes, ensure_ascii=False, indent=2) + "\n")
        (work / "training.json").write_text(json.dumps(details, ensure_ascii=False, indent=2) + "\n")
        matrices = {"classes": np.asarray(classes, dtype=str)}
        for part, (crops, rows) in portions.items():
            direct = _predict(model, crops, len(classes))
            loaded = load_predict_neural(work, crops, method="cell_cnn")["cell_cnn"]
            np.testing.assert_array_equal(loaded, direct)
            if not np.isfinite(loaded).all():
                raise RuntimeError(f"Nonfinite {part} classifier output.")
            matrices[part] = loaded
            matrices[part + "_ids"] = rows.cell_id.to_numpy(dtype=str)
        for name in ("cell_cnn.pt", "classes.json", "training.json"):
            (work / name).replace(model_dir / name)
    with tempfile.TemporaryDirectory(dir=score_file.parent) as work:
        pending = Path(work) / "scores.npz"
        np.savez_compressed(pending, **matrices)
        with np.load(pending, allow_pickle=False) as rebuilt:
            for key, expected in matrices.items():
                np.testing.assert_array_equal(rebuilt[key], expected)
        pending.replace(score_file)
    print(f"Best epoch {history['selected_epoch']}; all three saved matrices agree with fresh inference.", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data-dir", type=Path, default=ROOT / "data")
    p.add_argument("--extra-dir", type=Path, default=ROOT / "data/expanded")
    p.add_argument("--model-dir", type=Path, default=ROOT / "models/pair_study/classifier")
    p.add_argument("--scores", type=Path, default=ROOT / "results/pair_study/classifier_scores.npz")
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()
    fit(a.data_dir, a.extra_dir, a.model_dir, a.scores, a.seed)
