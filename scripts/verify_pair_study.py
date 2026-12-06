"""Audit the pair experiment and a small CLI ranking, using only distributable files."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/pair_study"
MODELS = ROOT / "models/pair_study"
DATA = ROOT / "data"


def csv(path):
    return pd.read_csv(path)


def read_data(stem):
    rows = csv(stem.with_suffix(".csv"))
    with np.load(stem.with_suffix(".npz"), allow_pickle=False) as archive:
        images = archive["images"]
    np.testing.assert_array_equal(rows.row_id, np.arange(len(images)))
    assert images.dtype == np.uint8 and images.shape[1:] == (32, 64) and rows.cell_id.is_unique
    return rows, images


def check_banks(base, base_images, extra, extra_images):
    old = base.split.eq("train")
    for group in ("original", "expanded"):
        rows, images = base[old].copy(), base_images[old]
        if group == "expanded":
            rows = pd.concat([rows, extra], ignore_index=True)
            images = np.concatenate((images, extra_images))
        counts = rows.cell_type.value_counts()
        keep = rows.cell_type.isin(counts[counts >= 10].index)
        rows = rows[keep].reset_index(drop=True)
        images = images[keep]
        folder = MODELS / ("pair_" + group)
        refs = csv(folder / "templates.csv")
        snapshot = torch.load(folder / "pair_verifier.pt", map_location="cpu", weights_only=True)
        assert not refs.duplicated(["cell_type", "tile"]).any() and refs.cell_id.is_unique
        assert snapshot["template_csv_sha256"] == digest(folder / "templates.csv")
        expected_counts = rows.groupby("cell_type").tile.nunique().clip(upper=8)
        pd.testing.assert_series_equal(refs.groupby("cell_type").size(), expected_counts, check_names=False)
        np.testing.assert_array_equal(refs.groupby("cell_type").cumcount() + 1, refs.ref_rank)
        indices = pd.Index(rows.cell_id).get_indexer(refs.cell_id)
        assert (indices >= 0).all()
        np.testing.assert_array_equal(indices, refs.train_index)
        expected = rows.iloc[indices]
        for col in ["cell_type", "tile", "orientation", "width_um", "height_um"]:
            np.testing.assert_array_equal(refs[col], expected[col])
        np.testing.assert_array_equal(snapshot["bank_images"].numpy(), images[indices])


def check_controlled(config, base, extra):
    summary = csv(OUT/"controlled_comparison.csv")
    published = csv(ROOT/"results/paired_test.csv")
    dimensions = pd.concat([base, extra])[["cell_type","width_um","height_um"]].drop_duplicates().set_index("cell_type")
    assert dimensions.index.is_unique
    for cohort, table in summary.groupby("cohort"):
        file_scope = "expanded_test" if cohort == "new_types_only" else cohort
        pairs = csv(OUT/(file_scope+"_pairs.csv.gz"))
        if cohort == "new_types_only":
            old_types = json.loads((ROOT/"models/detector.json").read_text())["classes"]
            pairs = pairs[~pairs.cell_type.isin(old_types) | ~pairs.counterfactual_type.isin(old_types)]
        assert pairs.cell_id.is_unique
        assert (pairs.cell_type != pairs.counterfactual_type).all()
        target_split = "val" if cohort == "original_val" else "test"
        assert set(pairs.cell_id) <= set(base.loc[base.split.eq(target_split), "cell_id"])
        np.testing.assert_array_equal(pairs[["width_um","height_um"]], dimensions.loc[pairs.counterfactual_type])
        if cohort=="original_test":
            for k in ["cell_id","cell_type","counterfactual_type"]:
                np.testing.assert_array_equal(pairs[k], published[k])
        for record in table.itertuples():
            positive = pairs[record.method+"_counterfactual"].to_numpy()
            negative = pairs[record.method+"_original"].to_numpy()
            known = np.isfinite(positive) & np.isfinite(negative)
            threshold = config["thresholds"][record.method]
            assert record.eligible == len(known) and record.n_pairs == known.sum()
            assert record.fp == (negative[known] >= threshold).sum()
            assert record.tp == (positive[known] >= threshold).sum()
            if cohort == "original_val":
                order = np.sort(positive[known])[::-1]
                target = int(np.ceil(config["target_validation_recall"] * len(order)))
                np.testing.assert_allclose(order[target - 1], threshold, atol=2e-5)


def check_native_pairs(config):
    records = csv(OUT/"native_test_comparison.csv")
    common = csv(OUT/"original_test_pairs.csv.gz").set_index(["cell_id","counterfactual_type"])
    native = csv(ROOT/"results/chipsuite_native.csv").query('split == "test"').set_index(["cell_id","counterfactual_type"])
    restricted = common.loc[native.index]
    assert restricted.index.is_unique and len(native) == len(restricted)
    for record in records.itertuples():
        if record.method == "chipsuite_published":
            original = native.risk_nominal.to_numpy()
            changed = native.risk_counterfactual.to_numpy()
            threshold = np.nextafter(1., np.inf)
        else:
            original = restricted[record.method+"_original"].to_numpy()
            changed = restricted[record.method+"_counterfactual"].to_numpy()
            threshold = config["thresholds"][record.method]
        assert np.isfinite(original).all() and np.isfinite(changed).all()
        assert record.n_pairs == len(restricted)
        assert record.fp == (original >= threshold).sum() and record.tp == (changed >= threshold).sum()


def check_external(config, external):
    risks = csv(OUT/"functional_scores.csv").set_index("cell_id")
    original = csv(ROOT/"results/chipsuite_physical.csv").set_index("cell_id")
    truth = external[~external.cell_type.str.startswith("FILL_")].set_index("cell_id")
    assert risks.index.is_unique and set(risks.index) == set(truth.index)
    mask = truth.loc[risks.index, "is_known_functional_change"].eq(1)
    np.testing.assert_array_equal(risks.is_known_functional_change, mask.to_numpy(dtype=int))
    assert mask.sum() == 6 and set(csv(OUT/"published_six.csv").cell_id) == set(mask.index[mask])
    np.testing.assert_allclose(risks.chipsuite_published, original.loc[risks.index].risk_nominal, equal_nan=True)
    names = [*config["thresholds"], "chipsuite_published"]
    in_common = risks[names].notna().all(axis=1)
    np.testing.assert_array_equal(in_common, risks.in_common)
    for record in csv(OUT/"functional_comparison.csv").itertuples():
        valid = in_common if record.cohort == "common" else risks[record.method].notna()
        scores = risks.loc[valid, record.method].to_numpy()
        labels = mask[valid].to_numpy()
        rule = scores > 1 if record.method == "chipsuite_published" else scores >= config["thresholds"][record.method]
        assert (record.positive, record.negative) == (labels.sum(), (~labels).sum())
        assert (record.tp, record.fp) == (rule[labels].sum(), rule[~labels].sum())
        assert record.fp_at_all_six == (scores[~labels] >= scores[labels].min()).sum()


def check_cli(rows, images):
    saved = csv(OUT/"ranking_external.csv").set_index("cell_id")
    assert saved.index.is_unique
    missing = rows.cell_id.isin(saved.index[saved.status.eq("unsupported_type")])
    ids = np.unique(np.r_[np.arange(0, len(rows), max(1,len(rows)//17)),
                          np.flatnonzero(rows.is_known_functional_change.eq(1)), np.flatnonzero(missing)[:3]])
    chosen = rows.iloc[ids].copy()
    chosen["row_id"] = np.arange(len(chosen))
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        np.savez_compressed(work/"external_cells.npz", images=images[ids])
        chosen.to_csv(work/"external_cells.csv", index=False)
        subprocess.run([sys.executable, str(ROOT/"pair_detector.py"), "--data-dir", str(work),
                        "--model-dir", str(MODELS), "--split", "external", "--output", str(work/"output.csv")],
                       check=True, cwd=work)
        result = csv(work/"output.csv").set_index("cell_id")
    expected = saved.loc[result.index]
    assert set(result.index) == set(chosen.cell_id)
    for k in ["status","predicted_type","pair_flag","combined_flag","first_project_reference_id",
              "candidate_reference_id","n_references"]:
        pd.testing.assert_series_equal(result[k], expected[k], check_dtype=False)
    for k in ["pair_score","one_reference_score","combined_score","classifier_expected_risk",
              "pair_score_predicted_type","p_mismatch_scenario_1pct"]:
        np.testing.assert_allclose(result[k], expected[k], equal_nan=True, atol=2e-4, rtol=2e-5)
    valid = result.status.eq("scored")
    assert result.loc[valid,"pair_score"].is_monotonic_decreasing
    assert result.loc[~valid, ["rank","pair_score","first_project_reference_id","pair_flag"]].isna().all().all()
    np.testing.assert_array_equal(result.loc[valid,"rank"], np.arange(1, valid.sum()+1))


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check_archive(archive):
    # Source TIFFs are intentionally unnecessary for both the detector and this audit.
    needed = ["pair_detector.py", "pair_study.py", "pair_verifier.py", "detector.py", "methods_neural.py",
              "experiment.py", "requirements.txt", "scripts/expanded_classifier.py",
              "scripts/verify_pair_study.py", "scripts/expand_training.py", "data/cells.npz", "data/cells.csv",
              "data/external_cells.npz", "data/external_cells.csv", "data/expanded/train_extra.csv",
              "data/expanded/train_extra.npz", "data/expanded/provenance.json", "data/expanded/verified.ready",
              "results/paired_test.csv",
              "results/chipsuite_physical.csv", "results/chipsuite_native.csv", "models/detector.json",
              "README.md", "output/pdf/sem-pair-study.pdf", "output/reference-bank.html", "output/pair-references.png"]
    for folder in (OUT, MODELS):
        needed.extend(str(file.relative_to(ROOT)) for file in folder.rglob("*") if file.is_file())
    with zipfile.ZipFile(archive) as z:
        names = z.namelist()
        entry_points = [n for n in names if Path(n).name == "pair_detector.py"]
        assert len(entry_points) == 1, "Ambiguous project root in archive."
        package_root = Path(entry_points[0]).parent
        for relative in needed:
            member_path = str(package_root / relative)
            assert names.count(member_path) == 1, f"Missing or ambiguous archive file: {relative}"
            with z.open(member_path) as member:
                assert hashlib.file_digest(member, "sha256").hexdigest() == digest(ROOT/relative), relative



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="optionally verify a complete project archive")
    args = parser.parse_args()
    base, base_images = read_data(DATA/"cells")
    extra, extra_images = read_data(DATA/"expanded/train_extra")
    external, ext_images = read_data(DATA/"external_cells")
    provenance = DATA/"expanded/provenance.json"
    assert (DATA/"expanded/verified.ready").read_text().strip() == digest(provenance)
    manifest = json.loads(provenance.read_text())
    for name, checksum in manifest["unchanged_base_sha256"].items():
        assert checksum == digest(DATA/name), name
    for name, checksum in manifest["expanded_sha256"].items():
        assert checksum == digest(DATA/"expanded"/name), name
    assert extra.split.eq("train").all()
    assert set(extra.cell_id).isdisjoint(set(base.cell_id) | set(external.cell_id))
    assert set(extra.tile).isdisjoint(set(base.tile) | set(external.tile))
    with np.load(OUT/"classifier_scores.npz", allow_pickle=False) as classes:
        vocab = json.loads((MODELS/"classifier/classes.json").read_text())
        np.testing.assert_array_equal(classes["classes"], vocab)
        for name, rows in (("val",base[base.split=="val"]),("test",base[base.split=="test"]),("external",external)):
            np.testing.assert_array_equal(classes[name+"_ids"], rows.cell_id)
            scores = classes[name]
            assert scores.shape == (len(rows), len(vocab)) and np.isfinite(scores).all()
            np.testing.assert_allclose(np.exp(scores).sum(axis=1), 1., atol=1e-6)
    check_banks(base, base_images, extra, extra_images)
    config = json.loads((MODELS/"operating.json").read_text())
    check_controlled(config, base, extra)
    check_native_pairs(config)
    check_external(config, external)
    check_cli(external, ext_images)
    if args.archive:
        check_archive(args.archive)
    print("Verified banks against source crops, fixed cohorts, alarm counts, classifier IDs and CLI outputs.", flush=True)


if __name__ == "__main__":
    main()
