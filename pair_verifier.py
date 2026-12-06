"""Shared binary verifier of an SEM crop against measured, GDS-labelled training exemplars."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F

from methods_neural import _batch


class PairNetwork(nn.Module):
    """The head compares two aligned spatial feature grids symmetrically."""
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 5, stride=2, padding=2, bias=False),
            nn.GroupNorm(4, 16), nn.SiLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1, bias=False),
            nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=1, bias=False),
            nn.GroupNorm(4, 24), nn.SiLU(),
            nn.AvgPool2d(2), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(24 * 4 * 8, 64), nn.SiLU(), nn.Linear(64, 1))

    def compare(self, a, b):
        return self.head((a - b).abs()).squeeze(-1)


def _check_images(images):
    images = np.asarray(images)
    if images.dtype != np.uint8 or images.ndim != 3 or images.shape[1:] != (32, 64):
        raise ValueError("Expected uint8 crops with shape N x 32 x 64.")
    return images


@torch.inference_mode()
def _encode(net, images):
    images = _check_images(images)
    features = torch.empty((len(images), 24 * 4 * 8))
    for start in range(0, len(images), 256):
        stop = min(start + 256, len(images))
        features[start:stop] = net.encoder(_batch(images[start:stop]))
    return features


class TrainingPairs:
    """Pair A1/A2, B1/B2 as matches and A1/B2, B1/A2 as mismatches."""
    def __init__(self, rows):
        ordered_groups = rows.groupby("cell_type", sort=True)
        self.names = sorted(ordered_groups.indices)
        self.members = [ordered_groups.indices[name] for name in self.names]
        self.tile = rows.tile.astype("category").cat.codes.to_numpy()
        geometries = rows[["width_um", "height_um"]].mul(1000).round().astype(int)
        geometries["cell_type"] = rows.cell_type
        shapes = geometries.drop_duplicates().set_index("cell_type")
        if not shapes.index.is_unique:
            raise ValueError("Each GDS type must have one physical size.")
        sizes = shapes.loc[self.names].to_numpy()
        counts = np.asarray([len(ids) for ids in self.members])
        self.alternatives = []
        for i, size in enumerate(sizes):
            eligible = (sizes == size).all(axis=1) & (counts >= 2)
            eligible[i] = False
            self.alternatives.append(np.flatnonzero(eligible))
        self.eligible = np.array([i for i in range(len(counts)) if counts[i] >= 2 and len(self.alternatives[i])], dtype=int)
        if not len(self.eligible):
            raise ValueError("No two supported classes of the same GDS dimensions with two examples each.")
        weights = np.sqrt(counts[self.eligible])
        self.weights = weights / weights.sum()

    def _second(self, rng, members, first, other):
        # Prefer a field different from both the positive and the negative partner's field.
        tile_a, tile_b = self.tile[first], self.tile[other]
        for _ in range(8):
            idx = members[rng.integers(len(members))]
            if self.tile[idx] != tile_a and self.tile[idx] != tile_b:
                return idx
        tiles = self.tile[members]
        for keep in ((tiles != tile_a) & (tiles != tile_b), tiles != tile_a, members != first):
            choices = members[keep]
            if len(choices):
                return choices[rng.integers(len(choices))]
        raise ValueError("Cannot draw two distinct training cells.")

    def sample(self, rng, count):
        types_a = rng.choice(self.eligible, size=count, p=self.weights)
        ids = np.empty((4, count), dtype=np.int64)
        for k, type_a in enumerate(types_a):
            choices = self.alternatives[type_a]
            type_b = choices[rng.integers(len(choices))]
            ma, mb = self.members[type_a], self.members[type_b]
            a, b = ma[rng.integers(len(ma))], mb[rng.integers(len(mb))]
            ids[:, k] = a, b, self._second(rng, ma, a, b), self._second(rng, mb, b, a)
        return ids


def _reference_rows(rows, features, groups, limit):
    records = []
    for name, ids in zip(groups.names, groups.members):
        feats = features[ids]
        distances = (feats - feats.mean(dim=0)).square().mean(dim=1).numpy()
        candidates = rows.iloc[ids].copy()
        candidates["distance_to_mean"] = distances
        candidates["train_index"] = ids
        representatives = (candidates.sort_values(["distance_to_mean", "cell_id"])
                           .drop_duplicates("tile").head(limit))
        representatives.insert(0, "ref_rank", np.arange(1, len(representatives) + 1))
        records.append(representatives)
    cols = ["cell_type", "ref_rank", "cell_id", "tile", "width_um", "height_um",
            "orientation", "train_index", "distance_to_mean"]
    return pd.concat(records, ignore_index=True)[cols]


class Verifier:
    """Frozen embeddings can be reused with any assignment of candidate reference types."""
    def __init__(self, net, bank_rows, bank_images):
        self.net = net.eval()
        self.templates = bank_rows.reset_index(drop=True)
        self.classes = sorted(self.templates.cell_type.unique())
        self.indices = self.templates.groupby("cell_type").indices
        self.bank = _encode(net, bank_images)

    def encode(self, images):
        return _encode(self.net, images)

    @torch.inference_mode()
    def score(self, features, expected_types, row_indices=None, n_refs=None):
        """Median uncalibrated mismatch logit; absent expected classes return NaN."""
        features = torch.as_tensor(features)
        expected = np.asarray(expected_types)
        indices = np.arange(len(features)) if row_indices is None else np.asarray(row_indices)
        if expected.ndim != 1 or indices.ndim != 1 or len(expected) != len(indices):
            raise ValueError("Expected one reference type and one source index per comparison.")
        if len(indices) and (indices.dtype.kind not in "iu" or indices.min() < 0 or indices.max() >= len(features)):
            raise ValueError("Invalid source image index.")
        if n_refs is not None and (not isinstance(n_refs, (int, np.integer)) or n_refs < 1):
            raise ValueError("n_refs must be a positive integer or None.")
        scores = np.full(len(indices), np.nan, dtype=np.float64)
        for name in np.unique(expected):
            if name not in self.indices:
                continue
            refs = self.bank[self.indices[name][:n_refs]]
            positions = np.flatnonzero(expected == name)
            for start in range(0, len(positions), 256):
                pos = positions[start:start + 256]
                query = features[indices[pos]]
                logits = self.net.compare(query[:, None, :], refs[None, :, :])
                # NumPy uses the mean of the two middle scores for an even-sized bank.
                scores[pos] = np.median(logits.numpy(), axis=1)
        return scores


def fit_verifier(train_images, train_rows, model_dir, seed=42, max_refs=8, epochs=18, steps_per_epoch=48):
    """Fit on canonical train crops only. The caller chooses the supported GDS classes."""
    images = _check_images(train_images)
    rows = train_rows.reset_index(drop=True).copy()
    if len(images) != len(rows) or not len(rows) or not rows.cell_id.is_unique:
        raise ValueError("Training images must match unique training placement IDs.")
    if "split" in rows and not rows.split.astype(str).str.startswith("train").all():
        raise ValueError("Expected training rows only.")
    if min(max_refs, epochs, steps_per_epoch) < 1:
        raise ValueError("Bank size, epochs and steps must be positive.")
    groups = TrainingPairs(rows)
    rng = np.random.default_rng(seed)
    torch.set_num_threads(min(3, torch.get_num_threads()))
    loss_history = []
    used = np.zeros(len(rows), dtype=bool)
    cross_field = np.zeros(2, dtype=int)
    quartets = 32
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        net = PairNetwork()
        optimizer = torch.optim.AdamW(net.parameters(), lr=0.0014, weight_decay=0.0003)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs, eta_min=0.00015)
        labels = torch.repeat_interleave(torch.tensor([0., 1.]), 2 * quartets)
        for epoch in range(epochs):
            losses = []
            for _ in range(steps_per_epoch):
                pair_ids = groups.sample(rng, quartets)
                a, b, ra, rb = pair_ids
                used[pair_ids] = True
                cross_field[0] += (groups.tile[a] != groups.tile[ra]).sum() + (groups.tile[b] != groups.tile[rb]).sum()
                cross_field[1] += (groups.tile[a] != groups.tile[rb]).sum() + (groups.tile[b] != groups.tile[ra]).sum()
                optimizer.zero_grad(set_to_none=True)
                ea, eb, era, erb = net.encoder(_batch(images[pair_ids.ravel()])).chunk(4)
                logits = torch.cat((net.compare(ea, era), net.compare(eb, erb),
                                    net.compare(ea, erb), net.compare(eb, era)))
                loss = F.binary_cross_entropy_with_logits(logits, labels)
                loss.backward()
                optimizer.step()
                losses.append(loss.item())
            scheduler.step()
            loss_history.append(float(np.mean(losses)))
            print(f"Pair verifier {epoch+1:2d}/{epochs}, train BCE {loss_history[-1]:.4f}", flush=True)

    model_dir = Path(model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    net.eval()
    codes = _encode(net, images)
    bank_rows = _reference_rows(rows, codes, groups, max_refs)
    bank_images = images[bank_rows.train_index.to_numpy()]
    del codes
    bank_rows.to_csv(model_dir / "templates.csv", index=False)
    template_hash = hashlib.sha256((model_dir / "templates.csv").read_bytes()).hexdigest()
    torch.save({"version": 1, "weights": net.state_dict(), "bank_images": torch.from_numpy(bank_images.copy()),
                "template_csv_sha256": template_hash}, model_dir / "pair_verifier.pt")
    eligible_names = {groups.names[i] for i in groups.eligible}
    coverage = rows[["cell_id", "cell_type", "tile"]].copy()
    coverage["same_size_pair_eligible"] = rows.cell_type.isin(eligible_names)
    coverage["used_in_pair_training"] = used
    coverage["chosen_as_reference"] = rows.cell_id.isin(bank_rows.cell_id)
    coverage.to_csv(model_dir / "training_coverage.csv.gz", index=False,
                    compression={"method": "gzip", "mtime": 0})
    count = 2 * quartets * steps_per_epoch * epochs
    summary = {
        "seed": seed, "epochs": epochs, "steps_per_epoch": steps_per_epoch, "quartets_per_step": quartets,
        "max_refs": max_refs, "bank_crops": len(bank_rows), "bank_types": len(groups.names),
        "eligible_pair_types": len(eligible_names),
        "no_equal_size_pair_training": sorted(set(groups.names) - eligible_names),
        "support_rows": len(rows), "eligible_pair_rows": int(rows.cell_type.isin(eligible_names).sum()),
        "distinct_training_rows_sampled": int(used.sum()), "match_pairs": count, "mismatch_pairs": count,
        "cross_tile_matches": int(cross_field[0]), "cross_tile_mismatches": int(cross_field[1]),
        "train_bce_by_epoch": loss_history,
    }
    (model_dir / "fit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return Verifier(net, bank_rows, bank_images)


def load_verifier(model_dir):
    model_dir = Path(model_dir)
    state = torch.load(model_dir / "pair_verifier.pt", map_location="cpu", weights_only=True)
    path = model_dir / "templates.csv"
    if state["version"] != 1 or hashlib.sha256(path.read_bytes()).hexdigest() != state["template_csv_sha256"]:
        raise ValueError("Unexpected checkpoint version or template manifest mismatch.")
    templates = pd.read_csv(path, dtype={"cell_type": str, "cell_id": str})
    net = PairNetwork()
    net.load_state_dict(state["weights"])
    return Verifier(net, templates, state["bank_images"].numpy())



def train_from_files(data_dir, model_dir, extra_dir=None, min_train=10, seed=42):
    """Build the training partition by physical ID and fit the shared verifier."""
    from detector import read_cells
    images, base_rows = read_cells(data_dir)
    mask = base_rows.split.eq("train").to_numpy()
    images, rows = images[mask], base_rows[mask]
    if extra_dir:
        extra = pd.read_csv(extra_dir / "train_extra.csv", keep_default_na=False,
                            dtype={"cell_type": str, "cell_id": str})
        with np.load(extra_dir / "train_extra.npz", allow_pickle=False) as data:
            extra_images = _check_images(data["images"])
        if not np.array_equal(extra.row_id, np.arange(len(extra_images))):
            raise ValueError("Expanded training metadata and crops are out of sync.")
        if set(base_rows.tile) & set(extra.tile) or set(base_rows.cell_id) & set(extra.cell_id):
            raise ValueError("Expanded and original fields must be disjoint.")
        rows = pd.concat([rows, extra], ignore_index=True)
        images = np.concatenate([images, extra_images])
    counts = rows.cell_type.value_counts()
    keep = rows.cell_type.isin(counts[counts >= min_train].index).to_numpy()
    return fit_verifier(images[keep], rows[keep], model_dir, seed=seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--extra-dir", type=Path)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--min-train", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    train_from_files(args.data_dir,args.model_dir,args.extra_dir,args.min_train,args.seed)


if __name__ == "__main__":
    main()
