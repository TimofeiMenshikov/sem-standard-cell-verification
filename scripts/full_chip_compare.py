"""Join native and neural decisions by physical GDS ID and compare on identical cells."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/full_chip"
DATA = ROOT / "data/full_chip"

METHODS = {
    "native_frozen": "ChipSuite, эталоны из обучающих полей",
    "native_online": "ChipSuite, эталоны по порядку обхода",
    "native_extended": "ChipSuite, дополненный набор эталонов",
    "native_leave_one_out": "ChipSuite, отдельный ориентированный эталон",
    "template_zncc": "Корреляция с усреднённым шаблоном",
    "template_sqdiff_shift": "Сопоставление со сдвигом, 32 × 64",
    "original_mlp": "Полносвязная сеть, 61 тип",
    "original_cnn": "Свёрточная сеть, 61 тип",
    "expanded_cnn": "Свёрточная сеть, 116 типов",
    "original_pair_single": "Парная сеть, 61 тип, один эталон",
    "original_pair_multi": "Парная сеть, 61 тип, до 8 эталонов",
    "expanded_pair_single": "Парная сеть, 116 типов, один эталон",
    "expanded_pair_multi": "Парная сеть, 116 типов, до 8 эталонов",
    "expanded_combined": "Свёрточная и парная сети вместе",
    "train_bank_pair": "Парная сеть, эталоны 309 типов из обучения",
    "peer_pair": "Парная сеть, отдельный эталон того же типа",
    "filler_cnn": "Сеть для проверки заполнителей",
}

# The specialist runs only on fillers. Exclude it from functional comparisons.
COMMON_FUNCTION = [method for method in METHODS if method != "filler_cnn"]
COMMON_FILL = ["native_online", "filler_cnn", "peer_pair", "expanded_pair_multi", "expanded_cnn"]


def load():
    rows = pd.read_csv(DATA / "cells.csv.gz", keep_default_na=False)
    if not np.array_equal(rows.row_id, np.arange(len(rows))) or not rows.cell_id.is_unique:
        raise ValueError("Full-chip metadata must follow unique GDS indices")
    func = rows.is_known_functional_change.to_numpy(dtype=bool)
    fill = np.zeros(len(rows), dtype=bool)
    confirmed = pd.read_csv(DATA / "confirmed_fillers.csv", keep_default_na=False)
    fill[confirmed.row_id.to_numpy()] = True
    with np.load(OUT / "neural_scores.npz", allow_pickle=False) as file:
        np.testing.assert_array_equal(file["row_id"], rows.row_id)
        risks = {m: file[m] for m in METHODS if m in file}
    with np.load(OUT / "baseline_flags.npz", allow_pickle=False) as file:
        for key in ["frozen", "online", "extended", "leave_one_out"]:
            flag = file[key + "_alarm"].copy()
            status = file[key + "_status"]
            if not np.array_equal(np.isfinite(flag), status == 0):
                raise ValueError(f"Native status disagrees with flags for {key}")
            risks["native_" + key] = flag
    with np.load(OUT / "template_scores.npz") as file:
        risks.update({k: file[k] for k in file})
    risks["peer_pair"] = np.load(OUT / "peer_pair_score.npy", allow_pickle=False)
    config = json.loads((OUT / "neural_methods.json").read_text())
    thresholds = config["thresholds"].copy()
    thresholds.update(pd.read_csv(ROOT / "results/comparison.csv").set_index("method").threshold_val.to_dict())
    thresholds["peer_pair"] = thresholds["expanded_pair_multi"]
    thresholds.update({k: 0.5 for k in METHODS if k.startswith("native_")})
    if risks.keys() != METHODS.keys() or fill.sum() != 4 or func.sum() != 6:
        raise ValueError("Missing method scores or published case labels")
    filler = rows.is_filler.to_numpy(dtype=bool)
    if np.any((func & filler) | (fill & ~filler)) or not all(a.shape == (len(rows),) for a in risks.values()):
        raise ValueError("Incorrect score or truth alignment")
    alarms = {k: (s > thresholds[k] if k in config["strict_greater"] else s >= thresholds[k])
              for k, s in risks.items()}
    return rows, filler, func | fill, risks, alarms


def summarize(select, actual, risk, flag, method, positive_total):
    scored = select & np.isfinite(risk)
    pos = scored & actual
    neg = scored & ~actual
    npos, nneg = int(pos.sum()), int(neg.sum())
    tp, fp = int(np.sum(pos & flag)), int(np.sum(neg & flag))
    result = dict(eligible=int(select.sum()), scored=npos+nneg, positives_total=positive_total,
                  positives_scored=npos, nominal_scored=nneg, tp=tp, fp=fp,
                  missed_among_scored=npos-tp, fp_per_10000=10000*fp/nneg if nneg else np.nan,
                  fp_at_all_known=np.nan)
    if npos and npos == positive_total:
        if method.startswith("native_"):
            if tp == npos:
                result["fp_at_all_known"] = fp
        else:
            result["fp_at_all_known"] = int(np.count_nonzero(risk[neg] >= risk[pos].min()))
    return result


def main():
    rows, is_filler, actual, risks, alarms = load()
    cohorts = {"all": np.ones(len(rows), bool), "fresh": rows.fresh.eq(1).to_numpy(),
               "new_area": rows.new_area.eq(1).to_numpy()}
    metrics, positions = [], []
    for kind, task in [("functional", ~is_filler), ("filler", is_filler)]:
        shared_methods = COMMON_FUNCTION if kind == "functional" else COMMON_FILL
        common = np.logical_and.reduce([np.isfinite(risks[m]) for m in shared_methods])
        for subset, area in cohorts.items():
            domain = task & area
            for m, score in risks.items():
                if m == "filler_cnn" and kind != "filler":
                    continue
                valid_pair = np.isfinite(risks["native_frozen"]) & np.isfinite(score)
                scopes = {"own": domain, "paired_native_frozen": domain & valid_pair}
                if m in shared_methods:
                    scopes["common"] = domain & common
                for support, query in scopes.items():
                    base = {"task": kind, "area": subset, "support": support, "method":m,
                            "universe":int(domain.sum()), "known_in_area":int(np.sum(actual & domain))}
                    metrics.append(dict(**base, **summarize(query, actual, score, alarms[m], m,
                                                           int(np.sum(actual & query)))))
                    if support == "paired_native_frozen":
                        metrics[-1]["baseline_fp_on_same"] = int(np.sum(query & ~actual & alarms["native_frozen"]))
                        metrics[-1]["baseline_tp_on_same"] = int(np.sum(query & actual & alarms["native_frozen"]))
                        metrics[-1]["both_fp_on_same"] = int(np.sum(query & ~actual & alarms[m] & alarms["native_frozen"]))
                if subset == "all":
                    valid = task & np.isfinite(score)
                    for j in np.flatnonzero(task & actual):
                        value = score[j]
                        positions.append(dict(cell_id=rows.cell_id.iat[j], cell_type=rows.cell_type.iat[j],
                                              task=kind, method=m, fresh=rows.fresh.iat[j], risk=value,
                                              flag=(int(alarms[m][j]) if np.isfinite(value) else np.nan),
                                              rank_min=(1 + np.sum(score[valid] > value)
                                                        if np.isfinite(value) else np.nan),
                                              rank_max=(np.sum(score[valid] >= value)
                                                        if np.isfinite(value) else np.nan)))
    pd.DataFrame(metrics).to_csv(OUT / "comparison.csv", index=False)
    pd.DataFrame(positions).to_csv(OUT / "known_cases.csv", index=False)
    public = rows[["cell_id", "cell_type", "tile", "fresh", "new_area", "is_filler"]].copy()
    public["known_change"] = actual.astype(int)
    for m in METHODS:
        public[m + "_alarm"] = pd.Series(alarms[m].astype("int8")).mask(~np.isfinite(risks[m])).astype("Int8")
    public["peer_pair_score"] = risks["peer_pair"]
    public.sort_values(["is_filler","peer_pair_score","cell_id"], ascending=[True,False,True],
                       na_position="last").to_csv(OUT / "cell_decisions.csv.gz",index=False,
                        float_format="%.8g",compression={"method":"gzip", "compresslevel":4,"mtime":0})
    print(f"Compared {len(METHODS)} methods. Wrote all {len(rows):,} unique cell decisions.")


if __name__ == "__main__":
    main()
