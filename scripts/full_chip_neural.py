"""Apply the frozen neural detectors to each physical placement of the 90 nm die."""

import argparse
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from methods_neural import _batch, _network  # noqa: E402
from pair_detector import combined_risk  # noqa: E402
from pair_verifier import Verifier, load_verifier  # noqa: E402


def read_json(path):
    return json.loads(path.read_text())


def classifier(model_dir, architecture):
    state = torch.load(
        model_dir / f"{architecture}.pt", map_location="cpu", weights_only=True
    )
    if state["architecture"] != architecture or state["version"] != 1:
        raise ValueError(f"Unsupported model in {model_dir}")
    net = _network(architecture, state["num_classes"])
    net.load_state_dict(state["weights"])
    return net.eval()


def read_train_crops(path, stem, existing_types):
    rows = pd.read_csv(path / f"{stem}.csv", keep_default_na=False)
    selected = rows.split.eq("train") & ~rows.cell_type.isin(existing_types)
    rows = rows[selected].copy()
    with np.load(path / f"{stem}.npz", allow_pickle=False) as archive:
        images = archive["images"][rows.row_id.to_numpy()]
    return rows, images


def extend_training_bank(verifier, data_dir, destination):
    """Retain the frozen 116-type bank; select new exemplars only for scarce training types."""
    sources = [
        read_train_crops(data_dir, "cells", verifier.classes),
        read_train_crops(data_dir / "expanded", "train_extra", verifier.classes),
    ]
    rare = pd.concat([r for r, _ in sources], ignore_index=True)
    images = np.concatenate([x for _, x in sources])
    if rare.cell_id.duplicated().any() or rare.cell_type.isin(verifier.classes).any():
        raise ValueError(
            "Supplemental references must be distinct physical training cells of new types."
        )
    features = verifier.encode(images)
    rare["source_index"] = np.arange(len(rare))
    rare["distance_to_mean"] = np.nan
    for positions in rare.groupby("cell_type").indices.values():
        query = features[positions]
        rare.loc[positions, "distance_to_mean"] = (
            (query - query.mean(0)).square().mean(1).numpy()
        )
    refs = (
        rare.sort_values(["cell_type", "distance_to_mean", "cell_id"])
        .drop_duplicates(["cell_type", "tile"])
        .groupby("cell_type", sort=False)
        .head(8)
        .copy()
    )
    refs["ref_rank"] = refs.groupby("cell_type").cumcount() + 1
    cols = ["cell_type", "ref_rank", "cell_id", "tile", "distance_to_mean"]
    all_refs = pd.concat([verifier.templates[cols], refs[cols]], ignore_index=True)
    all_refs["added_for_rare_type"] = ~all_refs.cell_type.isin(verifier.classes)
    all_refs.sort_values(["cell_type", "ref_rank"]).to_csv(destination, index=False)
    return Verifier(verifier.net, refs, images[refs.source_index.to_numpy()])


class Scorer:
    def __init__(self, root, output):
        model_dir = root / "models"
        study = model_dir / "pair_study"
        self.config = read_json(study / "operating.json")
        self.classes = {
            "original": np.array(read_json(model_dir / "detector.json")["classes"]),
            "expanded": np.array(read_json(study / "classifier" / "classes.json")),
        }
        self.classifiers = {
            "original_mlp": classifier(model_dir, "pixel_mlp"),
            "original_cnn": classifier(model_dir, "cell_cnn"),
            "expanded_cnn": classifier(study / "classifier", "cell_cnn"),
            "filler_cnn": classifier(model_dir / "filler_binary", "cell_cnn"),
        }
        self.pairs = {
            name: load_verifier(study / f"pair_{name}")
            for name in ["original", "expanded"]
        }
        self.rare = extend_training_bank(
            self.pairs["expanded"],
            root / "data",
            output / "neural_train_references.csv",
        )
        self.thresholds = self.config["thresholds"].copy()
        original = pd.read_csv(root / "results" / "comparison.csv").set_index("method")
        self.thresholds["original_mlp"] = float(
            original.loc["pixel_mlp", "threshold_val"]
        )
        self.thresholds["filler_cnn"] = read_json(
            root / "results" / "filler_binary.json"
        )["threshold"]
        self.thresholds["train_bank_pair"] = self.thresholds["expanded_pair_multi"]
        self.contract = {
            "thresholds": self.thresholds,
            "strict_greater": ["filler_cnn"],
            "classes": {k: v.tolist() for k, v in self.classes.items()},
            "total_train_bank_types": len(self.pairs["expanded"].classes)
            + len(self.rare.classes),
            "train_bank_frozen_types": len(self.pairs["expanded"].classes),
            "train_bank_extra_types": len(self.rare.classes),
            "filler_cnn_scores_only_projected_fillers": True,
            "argmax_columns": {
                "original_mlp_label": "original",
                "original_cnn_label": "original",
                "expanded_cnn_label": "expanded",
            },
            "score_missing": "NaN (outside model vocabulary, outside task or no complete image)",
            "scores_order": "row_id is the 0-based GDS placement index",
        }
        (output / "neural_methods.json").write_text(
            json.dumps(self.contract, indent=2) + "\n"
        )

    @torch.inference_mode()
    def score(self, images, rows):
        names = rows.cell_type.to_numpy()
        is_filler = rows.is_filler.to_numpy(dtype=bool)
        n = len(rows)
        result = {key: np.full(n, np.nan, dtype=np.float64) for key in self.thresholds}
        for column in self.contract["argmax_columns"]:
            result[column] = np.full(n, -1, dtype=np.int16)
        groups = {
            key: pd.Index(classes).get_indexer(names)
            for key, classes in self.classes.items()
        }
        for start in range(0, n, 128):
            end = min(start + 128, n)
            batch = _batch(images[start:end])
            sl = slice(start, end)
            for method, model in self.classifiers.items():
                if method == "filler_cnn":
                    local = np.flatnonzero(is_filler[sl])
                    if len(local):
                        result[method][start + local] = np.exp(
                            model(batch[local]).log_softmax(1)[:, 1].numpy()
                        )
                else:
                    logits = model(batch).log_softmax(1).numpy()
                    group = "expanded" if method == "expanded_cnn" else "original"
                    ids = groups[group][sl]
                    local = np.flatnonzero(ids >= 0)
                    result[method][start + local] = -logits[local, ids[local]]
                    result[method + "_label"][sl] = logits.argmax(1)
        for group, verifier in self.pairs.items():
            features = verifier.encode(images)
            for kind, nrefs in [("single", 1), ("multi", None)]:
                result[f"{group}_pair_{kind}"] = verifier.score(
                    features, names, n_refs=nrefs
                )
            if group == "expanded":
                extended = result["expanded_pair_multi"].copy()
                missing = np.flatnonzero(
                    ~np.isfinite(extended) & np.isin(names, self.rare.classes)
                )
                if len(missing):
                    extended[missing] = self.rare.score(
                        features, names[missing], row_indices=missing
                    )
                result["train_bank_pair"] = extended
        result["expanded_combined"] = combined_risk(
            result["expanded_cnn"], result["expanded_pair_multi"], self.config["scales"]
        )
        return result


def ready_path(ready_dir, tile):
    return ready_dir / (Path(tile).stem + ".ready")


def atomic_npz(path, **arrays):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    temp.replace(path)


def process(args, scorer, rows):
    images = np.load(args.data / "images.npy", mmap_mode="r", allow_pickle=False)
    if images.shape != (len(rows), 32, 64) or images.dtype != np.uint8:
        raise ValueError(
            "Image tensor shape or dtype inconsistent with the placement file."
        )
    eligible = rows.has_image.to_numpy(dtype=bool)
    groups = {
        key: group.row_id.to_numpy()
        for key, group in rows[eligible].groupby("tile", sort=True)
    }
    # A cache is scoped to the exact manifest, model configuration and inference code.
    fingerprint = hashlib.sha256(Path(__file__).read_bytes())
    fingerprint.update((args.data / "cells.csv.gz").read_bytes())
    fingerprint.update((args.output / "neural_train_references.csv").read_bytes())
    fingerprint.update(json.dumps(scorer.contract, sort_keys=True).encode())
    for checkpoint in sorted((ROOT / "models").rglob("*.pt")):
        fingerprint.update(checkpoint.read_bytes())
    cache = args.cache / fingerprint.hexdigest()[:16]
    cache.mkdir(parents=True, exist_ok=True)
    ready = args.data / "ready"
    pending = dict(groups)
    count = 0
    complete = args.data / "complete.ready"
    verified = False
    while pending:
        if not verified and complete.exists():
            with (args.data / "images.npy").open("rb") as stream:
                observed = hashlib.file_digest(stream, "sha256").hexdigest()
            if observed != complete.read_text().strip():
                raise ValueError(
                    "Full-chip SEM samples differ from their completed corpus digest."
                )
            verified = True
        made_progress = False
        for tile in list(pending):
            if not verified and not ready_path(ready, tile).exists():
                continue
            indices = pending.pop(tile)
            destination = cache / (Path(tile).stem + ".npz")
            if not destination.exists():
                result = scorer.score(images[indices], rows.iloc[indices])
                atomic_npz(destination, row_id=indices, **result)
            count += 1
            if count % 25 == 0:
                print(f"Scored {count}/{len(groups)} tiles", flush=True)
            made_progress = True
        if pending and not made_progress:
            if not args.watch:
                print(
                    f"{len(pending)} tiles pending; re-run for full output.", flush=True
                )
                return False
            time.sleep(8)
    combined = {k: np.full(len(rows), np.nan) for k in scorer.thresholds}
    for column in scorer.contract["argmax_columns"]:
        combined[column] = np.full(len(rows), -1, dtype=np.int16)
    for tile, indices in groups.items():
        with np.load(cache / (Path(tile).stem + ".npz"), allow_pickle=False) as archive:
            if not np.array_equal(indices, archive["row_id"]):
                raise RuntimeError(f"Cached image indices disagree for {tile}")
            for method in combined:
                combined[method][indices] = archive[method]
    atomic_npz(
        args.output / "neural_scores.npz", row_id=rows.row_id.to_numpy(), **combined
    )
    return True


def summarize(args, rows):
    config = read_json(args.output / "neural_methods.json")
    thresholds = config["thresholds"]
    with np.load(args.output / "neural_scores.npz", allow_pickle=False) as archive:
        if not np.array_equal(archive["row_id"], rows.row_id):
            raise ValueError("Scores and layout indices disagree")
        scores = {key: archive[key] for key in thresholds}
        predictions = {key: archive[key] for key in config["argmax_columns"]}
    truth = rows.is_known_functional_change.to_numpy(dtype=bool).copy()
    filler_file = args.data / "confirmed_fillers.csv"
    confirmed = pd.read_csv(
        filler_file if filler_file.exists() else ROOT / "data/confirmed_cases.csv",
        keep_default_na=False,
    )
    if "change_kind" in confirmed:
        confirmed = confirmed[confirmed.change_kind.eq("filler")]
    known_filler = rows.cell_id.isin(confirmed.cell_id).to_numpy()
    truth |= known_filler
    filler_truth_complete = known_filler.sum() == 4
    filler = rows.is_filler.to_numpy(dtype=bool)
    if truth[~filler].sum() != 6 or np.any(known_filler & ~filler):
        raise ValueError("Invalid functional/filler truth labels.")
    subsets = [
        ("all", np.ones(len(rows), bool)),
        ("fresh", rows.fresh.to_numpy(bool)),
        ("new_area", rows.new_area.to_numpy(bool)),
    ]
    operating_curve = []
    all_neural = [k for k in thresholds if k != "filler_cnn"]
    common = np.logical_and.reduce([np.isfinite(scores[k]) for k in all_neural])
    summary, cases = [], []
    for method, risk in scores.items():
        valid = np.isfinite(risk)
        alert = (
            risk > thresholds[method]
            if method in config["strict_greater"]
            else risk >= thresholds[method]
        )
        for split, mask in subsets:
            for kind, target in [("functional", ~filler), ("filler", filler)]:
                if method == "filler_cnn" and kind == "functional":
                    continue
                for support, shared in [
                    ("method", np.ones(len(rows), bool)),
                    ("all_neural_common", common),
                ]:
                    cohort = target & mask & shared
                    evaluated = cohort & valid
                    tp = np.count_nonzero(evaluated & truth & alert)
                    healthy_alerts = np.count_nonzero(evaluated & ~truth & alert)
                    if kind == "functional" and np.any(truth & evaluated):
                        positive_scores = np.sort(risk[truth & evaluated])[::-1]
                        negative_scores = risk[evaluated & ~truth]
                        for k in [5, 6]:
                            if len(positive_scores) >= k:
                                threshold = positive_scores[k - 1]
                                operating_curve.append(
                                    {
                                        "cohort": split,
                                        "support": support,
                                        "method": method,
                                        "target_found": k,
                                        "positive_in_cohort": int(
                                            np.sum(cohort & truth)
                                        ),
                                        "positive_scored": len(positive_scores),
                                        "negative_scored": len(negative_scores),
                                        "threshold_from_test_positives": threshold,
                                        "tp": int(np.sum(positive_scores >= threshold)),
                                        "fp": int(np.sum(negative_scores >= threshold)),
                                    }
                                )
                    complete = kind == "functional" or filler_truth_complete
                    summary.append(
                        {
                            "cohort": split,
                            "kind": kind,
                            "support": support,
                            "method": method,
                            "population": np.count_nonzero(cohort),
                            "scored": np.count_nonzero(evaluated),
                            "no_complete_image": np.count_nonzero(
                                cohort & ~rows.has_image.to_numpy(bool)
                            ),
                            "unsupported": np.count_nonzero(
                                cohort & ~valid & rows.has_image.to_numpy(bool)
                            ),
                            "known_positive": np.count_nonzero(cohort & truth),
                            "positive_scored": np.count_nonzero(evaluated & truth),
                            "tp": tp,
                            "known_negative_scored": np.count_nonzero(
                                evaluated & ~truth
                            )
                            if complete
                            else None,
                            "fp": healthy_alerts if complete else None,
                            "other_alerts": healthy_alerts,
                            "total_alerts": healthy_alerts + tp,
                            "labels_complete": complete,
                        }
                    )
        for pos in np.flatnonzero(truth):
            if method == "filler_cnn" and not filler[pos]:
                continue
            cases.append(
                {
                    "cell_id": rows.cell_id.iat[pos],
                    "cell_type": rows.cell_type.iat[pos],
                    "kind": "filler" if filler[pos] else "functional",
                    "fresh": rows.fresh.iat[pos],
                    "method": method,
                    "score": risk[pos],
                    "threshold": thresholds[method],
                    "flag": alert[pos] if valid[pos] else None,
                }
            )
    accuracy = []
    for column, group in config["argmax_columns"].items():
        vocabulary = pd.Index(config["classes"][group])
        expected = vocabulary.get_indexer(rows.cell_type)
        method = column.removesuffix("_label")
        for split, mask in subsets:
            for kind, target in [("functional", ~filler), ("filler", filler)]:
                sel = mask & target & ~truth & np.isfinite(scores[method])
                correct = np.count_nonzero(predictions[column][sel] == expected[sel])
                accuracy.append(
                    {
                        "cohort": split,
                        "kind": kind,
                        "method": method,
                        "scored_excluding_known_changes": int(sel.sum()),
                        "correct_expected_type": correct,
                        "accuracy": correct / sel.sum() if sel.any() else None,
                        "labels_complete": kind == "functional"
                        or filler_truth_complete,
                    }
                )
    pd.DataFrame(operating_curve).to_csv(
        args.output / "neural_posthoc.csv", index=False
    )
    pd.DataFrame(summary).to_csv(args.output / "neural_summary.csv", index=False)
    pd.DataFrame(cases).to_csv(args.output / "neural_cases.csv", index=False)
    pd.DataFrame(accuracy).to_csv(args.output / "neural_accuracy.csv", index=False)
    print(
        pd.DataFrame(summary)
        .query("kind=='functional' and cohort=='fresh' and support=='method'")[
            ["method", "scored", "tp", "fp"]
        ]
        .to_string(index=False),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data" / "full_chip")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "full_chip")
    parser.add_argument("--cache", type=Path, default=ROOT / "tmp" / "full_chip_neural")
    parser.add_argument(
        "--watch",
        action="store_true",
        help="wait for further images while the data preparation runs",
    )
    parser.add_argument(
        "--summarize-only",
        action="store_true",
        help="refresh metrics, including new verified filler labels",
    )
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=True)
    required = [args.data / "cells.csv.gz", args.data / "images.npy"]
    if args.watch:
        while not all(p.exists() for p in required):
            time.sleep(5)
    rows = pd.read_csv(args.data / "cells.csv.gz", keep_default_na=False)
    if (
        not np.array_equal(rows.row_id, np.arange(len(rows)))
        or not rows.cell_id.is_unique
    ):
        raise ValueError("Invalid physical IDs in placement inventory")
    if not args.summarize_only:
        scorer = Scorer(ROOT, args.output)
        if not process(args, scorer, rows):
            return
    summarize(args, rows)


if __name__ == "__main__":
    main()
