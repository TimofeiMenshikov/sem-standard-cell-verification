"""Fit the binary filler/functional SEM classifier and audit the original ChipSuite demo."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from detector import read_cells
from methods_neural import _batch, _network, _predict, load_predict_neural


def train_binary(x, y, xv, yv, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = _network("cell_cnn", 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0015, weight_decay=0.0005)
    weights = torch.as_tensor(np.sqrt(len(y) / (2 * np.bincount(y))), dtype=torch.float32)
    losses, best, best_epoch, saved = [], np.inf, 0, None
    for epoch in range(1, 25):
        model.train()
        order = rng.permutation(len(y))
        for start in range(0, len(order), 96):
            ids = order[start : start + 96]
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(_batch(x[ids])), torch.from_numpy(y[ids]), weight=weights)
            loss.backward()
            optimizer.step()
        scores = _predict(model, xv, 2)
        val_loss = float(np.mean([-scores[yv == k, k].mean() for k in (0, 1)]))
        losses.append(val_loss)
        if val_loss < best - 1e-5:
            best, best_epoch = val_loss, epoch
            saved = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if epoch - best_epoch >= 5:
            break
    model.load_state_dict(saved)
    return model, {"selected_epoch": best_epoch, "validation_macro_nll": losses}


def main(root):
    seed = 42
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    images, rows = read_cells(root / "data")
    y = (~rows.cell_type.str.startswith("FILL_")).to_numpy(dtype=np.int64)
    train, val = (rows.split.eq(split).to_numpy() for split in ("train", "val"))
    model, history = train_binary(images[train], y[train], images[val], y[val], seed)
    val_filler = val & (y == 0)
    val_scores = np.exp(_predict(model, images[val_filler], 2)[:, 1])
    threshold = float(np.quantile(val_scores, 0.99, method="higher"))
    model_dir = root / "models" / "filler_binary"
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"version": 1, "architecture": "cell_cnn", "num_classes": 2, "seed": seed,
                "weights": model.state_dict(), "classes": ["filler", "functional"],
                "functional_score_threshold": threshold, "decision": "strict_greater",
                **history}, model_dir / "cell_cnn.pt")

    # Only now open demo decisions and the independently verified publication labels.
    output = root / "results"
    checks = pd.read_csv(output / "chipsuite_demo" / "all_checks.csv")
    confirmed = pd.read_csv(root / "data" / "confirmed_cases.csv").query('change_kind == "filler"')
    demo = checks[["cell_id", "candidate"]].rename(columns={"candidate": "chipsuite_flag"})
    demo = demo.merge(rows[["cell_id", "cell_type", "row_id", "split", "tile"]],
                      on="cell_id", how="left", validate="one_to_one")
    covered = demo.row_id.notna()
    if not (demo.loc[covered, "split"].eq("test").all()
            and demo.loc[covered, "cell_type"].str.startswith("FILL_").all()):
        raise ValueError("Expected distinct held-out filler crops.")
    if len(confirmed) != 1 or not demo.loc[covered, "cell_id"].isin(confirmed.cell_id).any():
        raise ValueError("Expected the paper-confirmed demo filler in the held-out crops.")
    demo["confirmed_change"] = demo.cell_id.isin(confirmed.cell_id)
    demo["status"] = np.where(covered, "scored", "no_complete_project_crop")
    input_rows = demo.loc[covered, "row_id"].to_numpy(dtype=np.int64)
    scores = load_predict_neural(model_dir, images[input_rows], "cell_cnn")["cell_cnn"]
    if not np.array_equal(scores, _predict(model, images[input_rows], 2)):
        raise RuntimeError("Reloaded binary classifier scores differ from training-time scores.")
    demo.loc[covered, "p_functional"] = np.exp(scores[:, 1])
    demo["cnn_flag"] = pd.array(demo.p_functional.gt(threshold), dtype="boolean")
    demo.loc[~covered, "cnn_flag"] = pd.NA
    for column, how in (("rank_min", "min"), ("rank_max", "max")):
        demo[column] = demo.p_functional.rank(method=how, ascending=False).astype("Int64")
    demo = demo.sort_values(["rank_min", "cell_id"]).reset_index(drop=True)
    demo.to_csv(output / "filler_binary_demo.csv", index=False)
    scored = demo[demo.status.eq("scored")]
    nominal = scored[~scored.confirmed_change]
    case = scored[scored.confirmed_change].iloc[0]
    report = {
        "seed": seed, "train_rows": int(train.sum()), "train_fillers": int((train & (y == 0)).sum()),
        "validation_rows": int(val.sum()), "validation_fillers": int(val_filler.sum()), **history,
        "score": "P(functional | crop) from a two-class CNN",
        "threshold_rule": "strictly greater than validation filler quantile 0.99, method=higher",
        "threshold": threshold, "validation_filler_alerts": int((val_scores > threshold).sum()),
        "original_demo_fillers": len(demo), "covered": len(scored), "missing_crops": len(demo) - len(scored),
        "nominal_covered": len(nominal), "nominal_alerts": int(nominal.cnn_flag.sum()),
        "chipsuite_nominal_alerts_on_intersection": int(nominal.chipsuite_flag.sum()),
        "case_id": str(case.cell_id), "case_score": float(case.p_functional),
        "case_flag": bool(case.cnn_flag), "case_rank_min": int(case.rank_min),
        "case_rank_max": int(case.rank_max), "chipsuite_case_flag": bool(case.chipsuite_flag),
    }
    (output / "filler_binary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "validation_macro_nll"}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    main(parser.parse_args().root.resolve())
