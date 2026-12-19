"""Validation-select a weighted CatBoost/XGBoost/temporal-GNN score blend."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src.evaluate import compute_classification_metrics
from src.models import (
    apply_weighted_score_blend,
    pick_best_f1_threshold,
    select_weighted_score_blend,
)


def _load_scores(path: Path, column: str, tx_ids: np.ndarray) -> np.ndarray:
    if not path.exists():
        raise FileNotFoundError(f"Missing model prediction file: {path}")
    frame = pd.read_csv(path)
    if "tx_id" not in frame or column not in frame:
        raise ValueError(f"{path} must have 'tx_id' and '{column}' columns")
    if frame["tx_id"].duplicated().any():
        raise ValueError(f"{path} contains duplicate transaction IDs")
    indexed = frame.set_index("tx_id")
    missing = pd.Index(tx_ids).difference(indexed.index)
    if len(missing):
        raise ValueError(f"{path} is missing {len(missing)} requested transaction IDs")
    return indexed.loc[tx_ids, column].to_numpy(dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--step", type=float, default=0.1, help="Validation weight grid step (default: 0.1).")
    parser.add_argument("--cache", type=Path, default=None, help="Feature cache path; defaults to results/feature_cache_path.txt.")
    parser.add_argument("--gnn-predictions", type=Path, default=None)
    args = parser.parse_args()

    out = Path("results")
    cache_path = args.cache or Path((out / "feature_cache_path.txt").read_text(encoding="utf-8").strip())
    data = pd.read_parquet(cache_path)
    split = data["split"].to_numpy()
    val_mask, test_mask = split == "val", split == "test"
    val_ids = data.loc[val_mask, "tx_id"].to_numpy()
    test_ids = data.loc[test_mask, "tx_id"].to_numpy()
    y_val = data.loc[val_mask, "label"].to_numpy(dtype=np.int8)

    gnn_path = args.gnn_predictions
    if gnn_path is None:
        candidates = [
            out / f"temporal_gnn_seed_{args.seed}" / "temporal_gnn_predictions.csv",
            Path("work/gnn_trials") / f"selected_g2_g5_seed_{args.seed}" / "temporal_gnn_predictions.csv",
        ]
        if args.seed == 42:
            candidates.append(out / "temporal_gnn_predictions.csv")
        gnn_path = next((path for path in candidates if path.exists()), candidates[0])

    model_files = {
        "xgboost": (Path("work/model_predictions") / f"xgboost_m1_full_seed_{args.seed}.csv", "score"),
        "catboost": (Path("work/model_predictions") / f"catboost_m1_seed_{args.seed}.csv", "score"),
        "temporal_gnn": (gnn_path, "temporal_gnn_score"),
    }
    validation_scores = {
        name: _load_scores(path, column, val_ids)
        for name, (path, column) in model_files.items()
    }
    test_scores = {
        name: _load_scores(path, column, test_ids)
        for name, (path, column) in model_files.items()
    }

    weights, blend_val, blend_threshold, blend_validation = select_weighted_score_blend(
        y_val, validation_scores, step=args.step
    )
    individual = {}
    individual_thresholds = {}
    for name, scores in validation_scores.items():
        threshold, val_f1 = pick_best_f1_threshold(y_val, scores)
        individual_thresholds[name] = threshold
        individual[name] = {
            "validation_pr_auc": float(average_precision_score(y_val, scores)),
            "validation_f1": val_f1,
            "threshold": threshold,
        }

    y_test = data.loc[test_mask, "label"].to_numpy(dtype=np.int8)
    blend_test = apply_weighted_score_blend(test_scores, weights)
    test_metrics = {
        name: compute_classification_metrics(y_test, scores, individual_thresholds[name])
        for name, scores in test_scores.items()
    }
    test_metrics["weighted_blend"] = compute_classification_metrics(
        y_test, blend_test, blend_threshold
    )
    result = {
        "protocol": "Blend weights selected by validation PR-AUC; thresholds selected by validation F1; test labels used only after choices are locked.",
        "seed": args.seed,
        "weight_step": args.step,
        "validation_blend": blend_validation,
        "weights": weights,
        "blend_threshold": blend_threshold,
        "individual_validation": individual,
        "test_metrics": test_metrics,
        "prediction_files": {name: str(path) for name, (path, _) in model_files.items()},
    }
    target = out / f"weighted_ensemble_seed_{args.seed}.json"
    target.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    print(f"Saved {target}", flush=True)


if __name__ == "__main__":
    main()
