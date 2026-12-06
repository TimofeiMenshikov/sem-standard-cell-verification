"""Extend the frozen pair verifier to rare types, excluding a cell from its own references."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pair_verifier import load_verifier


@torch.inference_mode()
def fallback_scores(rows, images, refs, model):
    """Return overrides only. Every other row keeps its training-bank score."""
    ref_groups = refs.sort_values(["cell_type", "ref_rank"]).groupby("cell_type")
    bank = {name: g.cell_id.str[3:].to_numpy(dtype=int) for name, g in ref_groups}
    fixes = []
    coords = rows[["grid_x", "grid_y"]].to_numpy(dtype=int)
    type_rows = rows.groupby("cell_type", sort=True).indices
    for name, members in type_rows.items():
        existing = bank.get(name, np.array([], dtype=int))
        if not len(existing):
            targets = members
        else:
            targets = existing
        for target in targets:
            peers = existing[existing != target]
            source = "other_training_references"
            if not len(peers):
                peers = members[members != target]
                if len(peers):
                    dist = np.abs(coords[peers] - coords[target]).max(1)
                    for cut, label in [(2, "other_nonadjacent_fields"), (1, "other_fields"), (0, "same_field")]:
                        if np.any(dist >= cut):
                            peers = peers[dist >= cut]
                            source = label
                            break
                else:
                    fixes.append((target, name, "only_specimen", "", np.nan))
                    continue
                # This branch concerns rare types. Select up to eight instances
                # on separate fields nearest to the eligible cohort's feature mean.
                feats = model.encode(images[peers])
                distance = (feats - feats.mean(0)).square().mean(1).numpy()
                order = np.lexsort((peers, distance))
                keep = []
                used_fields = set()
                for j in order:
                    field = tuple(coords[peers[j]])
                    if field not in used_fields:
                        keep.append(j)
                        used_fields.add(field)
                    if len(keep) == 8:
                        break
                peers = peers[keep]
                ref_features = feats[keep]
            else:
                ref_features = model.encode(images[peers])
            if np.any(peers == target) or not np.all(rows.cell_type.to_numpy()[peers] == name):
                raise ValueError(f"Incorrect reference selected for {target}")
            y = model.encode(images[target:target + 1])
            score = float(np.median(model.net.compare(y, ref_features).numpy()))
            fixes.append((target, name, source, "|".join(f"90-{p:06d}" for p in peers), score))
    return pd.DataFrame(fixes, columns=["row_id", "cell_type", "reference_source", "reference_ids", "risk"])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    args = p.parse_args()
    root = args.root
    torch.set_num_threads(2)
    data = root / "data/full_chip"
    out = root / "results/full_chip"
    rows = pd.read_csv(data / "cells.csv.gz", usecols=["row_id","grid_x","grid_y","cell_type"],
                       keep_default_na=False)
    images = np.load(data / "images.npy", mmap_mode="r")
    references = pd.read_csv(out / "neural_train_references.csv", keep_default_na=False)
    with np.load(out / "neural_scores.npz", allow_pickle=False) as scores:
        risk = scores["train_bank_pair"].copy()
    if not np.array_equal(rows.row_id, np.arange(len(images))) or len(risk) != len(images):
        raise ValueError("Full-chip images and neural scores have different row order")
    model = load_verifier(root / "models/pair_study/pair_expanded")
    fixes = fallback_scores(rows, images, references, model)
    risk[fixes.row_id.to_numpy()] = fixes.risk
    count = rows.groupby("cell_type").row_id.transform("size").to_numpy()
    np.testing.assert_array_equal(np.isfinite(risk), count > 1)
    fixes.to_csv(out / "peer_reference_overrides.csv.gz", index=False)
    np.save(out / "peer_pair_score.npy", risk)
    print(json.dumps({"scored":int(np.isfinite(risk).sum()), "unavailable_singletons":int((count == 1).sum()),
                      "override_counts":fixes.reference_source.value_counts().to_dict()}, indent=2))


if __name__ == "__main__":
    main()
