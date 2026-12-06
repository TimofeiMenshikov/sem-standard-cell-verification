"""Rank a frozen list of ChipSuite alarms for manual review on the 90 nm die.

This evaluation reorders the same functional positions under every ranking
policy. No score threshold is changed and no alarm is added or removed.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
METHODS = ("expanded_cnn", "expanded_pair_multi", "expanded_combined", "peer_pair")
SCAN = "native_scan_order"


def rank_alarm_ids(ids, observed_tile, scores):
    """Return 1-based queue order without access to the true-change labels."""
    # The native sweep keeps the tile ordering in the NPZ. Within each TIFF,
    # BboxGenerator visits the GDS placement indices in ascending order.
    orders = {SCAN: ids[np.lexsort((ids, observed_tile[ids]))]}
    for name in METHODS:
        value = scores[name][ids]
        # Unscored positions remain reviewable at the end in GDS order.
        sort_key = np.where(np.isfinite(value), -value, np.inf)
        orders[name] = ids[np.lexsort((ids, sort_key))]
    return orders


def evaluate(base, out):
    meta = pd.read_csv(
        base / "cells.csv.gz",
        usecols=[
            "row_id",
            "cell_id",
            "cell_type",
            "is_filler",
            "fresh",
            "is_known_functional_change",
        ],
        keep_default_na=False,
    )
    n = len(meta)
    row_ids = meta.row_id.to_numpy()
    if not np.array_equal(row_ids, np.arange(n)) or not meta.cell_id.is_unique:
        raise ValueError("Table does not follow unique GDS placement indices")
    with np.load(out / "neural_scores.npz", allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["row_id"], row_ids)
        scores = {name: archive[name] for name in METHODS if name != "peer_pair"}
    scores["peer_pair"] = np.load(out / "peer_pair_score.npy", allow_pickle=False)
    if any(x.shape != (n,) for x in scores.values()):
        raise ValueError("Neural results do not align with the index")
    functional = meta.is_filler.to_numpy() == 0
    cohorts = {"all": functional, "fresh": functional & meta.fresh.eq(1).to_numpy()}
    truth = meta.is_known_functional_change.to_numpy(dtype=bool)
    if truth.sum() != 6 or not (
        functional[truth].all() and cohorts["fresh"][truth].all()
    ):
        raise ValueError(
            "Expected all six published functional positions in both areas"
        )
    summaries, cases, queue_tables = [], [], []
    with np.load(out / "baseline_flags.npz", allow_pickle=False) as archive:
        observed_tile = archive["observed_tile"]
        tile_names = archive["tile_names"]
        for detector in ("online", "frozen"):
            flagged = archive[detector + "_alarm"] == 1
            valid = archive[detector + "_status"] == 0
            if np.any(flagged & ~valid) or np.any(observed_tile[flagged] < 0):
                raise ValueError("Invalid native alarm without a scored native tile")
            for cohort, area in cohorts.items():
                ids = row_ids[area & flagged]
                orders = rank_alarm_ids(ids, observed_tile, scores)
                published = row_ids[area & truth]
                for name, sorted_ids in orders.items():
                    if not np.array_equal(np.sort(sorted_ids), ids):
                        raise ValueError("Reranking removed or added an alarm")
                    hit = truth[sorted_ids]
                    ranks = np.flatnonzero(hit) + 1
                    position = dict(zip(sorted_ids[hit], ranks))
                    complete = len(ranks) == len(published)
                    span = int(ranks[-1]) if complete else None
                    ordered_scores = (
                        np.full(len(ids), np.nan)
                        if name == SCAN
                        else scores[name][sorted_ids]
                    )
                    summaries.append(
                        dict(
                            detector=detector,
                            area=cohort,
                            ranking=name,
                            queue_count=len(ids),
                            true_alarms=len(ranks),
                            false_alarms=len(ids) - len(ranks),
                            missing_neural_scores=None
                            if name == SCAN
                            else int((~np.isfinite(ordered_scores)).sum()),
                            reviewed_until_all_six=span,
                            normal_reviewed_until_all_six=(
                                span - 6 if complete else None
                            ),
                            observed_ranks=" ".join(map(str, ranks)),
                        )
                    )
                    for i in published:
                        cases.append(
                            dict(
                                detector=detector,
                                area=cohort,
                                ranking=name,
                                cell_id=meta.cell_id.iat[i],
                                cell_type=meta.cell_type.iat[i],
                                in_queue=int(i in position),
                                rank=position.get(i),
                            )
                        )
                    queue_tables.append(
                        pd.DataFrame(
                            dict(
                                detector=detector,
                                area=cohort,
                                ranking=name,
                                rank=np.arange(1, len(ids) + 1),
                                cell_id=meta.cell_id.to_numpy()[sorted_ids],
                                cell_type=meta.cell_type.to_numpy()[sorted_ids],
                                native_tile=tile_names[observed_tile[sorted_ids]],
                                neural_score=ordered_scores,
                                is_known_functional_change=hit.astype(int),
                            )
                        )
                    )
    summary = pd.DataFrame(summaries)
    summary["missing_neural_scores"] = summary.missing_neural_scores.astype("Int64")
    summary.to_csv(out / "review_queue_summary.csv", index=False)
    pd.DataFrame(cases).to_csv(out / "review_queue_cases.csv", index=False)
    pd.concat(queue_tables, ignore_index=True).to_csv(
        out / "review_queue_order.csv.gz",
        index=False,
        compression={"method": "gzip", "compresslevel": 6, "mtime": 0},
        float_format="%.12g",
    )
    print(summary.to_string(index=False), flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=ROOT / "data/full_chip")
    cli.add_argument("--results", type=Path, default=ROOT / "results/full_chip")
    args = cli.parse_args()
    evaluate(args.data, args.results)


if __name__ == "__main__":
    main()
