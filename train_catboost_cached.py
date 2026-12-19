"""Train a full-data CatBoost M1 challenger from the cached chronological features."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostClassifier
from sklearn.metrics import average_precision_score

from src.evaluate import aggregate_seed_metrics, compute_classification_metrics
from src.models import pick_best_f1_threshold


def main() -> None:
    config = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    out = Path(config.get("output_dir", "results"))
    cache_path = Path((out / "feature_cache_path.txt").read_text(encoding="utf-8").strip())
    metadata = json.loads((out / "feature_cache_metadata.json").read_text(encoding="utf-8"))
    data = pd.read_parquet(cache_path)

    cat_cols = metadata.get("categorical_columns", [])
    required_cats = {"cat_payment_format", "cat_payment_currency", "cat_receiving_currency"}
    if not required_cats.issubset(cat_cols) or not required_cats.issubset(data.columns):
        raise RuntimeError(
            "This feature cache predates raw categorical support. Rebuild it with "
            "prepare_feature_cache.py before running the CatBoost challenger."
        )

    groups = metadata["feature_groups"]
    # M1 is G1-G5. Drop the integer hashes used by XGBoost; CatBoost receives the
    # original low-cardinality fields as categorical columns instead.
    m1_groups = ["G1", "G2", "G3", "G4"] + (["G5"] if groups.get("G5") else [])
    hashed_categories = {
        "g1_payment_format_code",
        "g1_payment_currency_code",
        "g1_receiving_currency_code",
    }
    feature_cols = [
        column
        for group in m1_groups
        for column in groups[group]
        if column not in hashed_categories
    ]
    columns = feature_cols + list(cat_cols)
    missing = set(columns + ["label", "split", "tx_id"]) - set(data.columns)
    if missing:
        raise RuntimeError(f"Feature cache is missing required columns: {sorted(missing)}")

    train = data["split"].to_numpy() == "train"
    val = data["split"].to_numpy() == "val"
    test = data["split"].to_numpy() == "test"
    y_train = data.loc[train, "label"].to_numpy(dtype=np.int8)
    y_val = data.loc[val, "label"].to_numpy(dtype=np.int8)
    y_test = data.loc[test, "label"].to_numpy(dtype=np.int8)
    positive_weight = float(np.sqrt((y_train == 0).sum() / max(1, (y_train == 1).sum())))

    model_cfg = config.get("models", {}).get("catboost", {})
    iterations = int(model_cfg.get("iterations", 800))
    depth = int(model_cfg.get("depth", 8))
    learning_rate = float(model_cfg.get("learning_rate", 0.04))
    early_stopping = int(model_cfg.get("early_stopping_rounds", 60))
    thread_count = int(model_cfg.get("thread_count", 4))
    top_k = [float(value) for value in config.get("evaluation", {}).get("top_k_fractions", [0.001, 0.01])]
    records = []
    prediction_dir = Path("work/model_predictions")
    prediction_dir.mkdir(parents=True, exist_ok=True)

    for seed in [int(value) for value in config.get("seeds", [42, 123, 2024])]:
        started = time.perf_counter()
        model = CatBoostClassifier(
            iterations=iterations,
            depth=depth,
            learning_rate=learning_rate,
            loss_function="Logloss",
            eval_metric="PRAUC:type=Classic;use_weights=False",
            class_weights=[1.0, positive_weight],
            random_seed=seed,
            thread_count=thread_count,
            cat_features=list(cat_cols),
            od_type="Iter",
            od_wait=early_stopping,
            allow_writing_files=False,
            verbose=False,
        )
        print(f"CatBoost M1 seed={seed}: fitting on all {int(train.sum()):,} training rows", flush=True)
        model.fit(
            data.loc[train, columns],
            y_train,
            eval_set=(data.loc[val, columns], y_val),
            early_stopping_rounds=early_stopping,
            verbose=200,
        )
        val_scores = model.predict_proba(data.loc[val, columns])[:, 1]
        threshold, val_f1 = pick_best_f1_threshold(y_val, val_scores)
        test_scores = model.predict_proba(data.loc[test, columns])[:, 1]
        prediction_rows = pd.concat(
            [
                pd.DataFrame({"tx_id": data.loc[val, "tx_id"].to_numpy(), "split": "val", "score": val_scores}),
                pd.DataFrame({"tx_id": data.loc[test, "tx_id"].to_numpy(), "split": "test", "score": test_scores}),
            ],
            ignore_index=True,
        )
        prediction_path = prediction_dir / f"catboost_m1_seed_{seed}.csv"
        prediction_rows.to_csv(prediction_path, index=False)
        metrics = compute_classification_metrics(y_test, test_scores, threshold, top_k_fractions=top_k)
        record = {
            "model": "CatBoost_M1_native_categories",
            "seed": seed,
            "train_rows": int(train.sum()),
            "positive_class_weight": positive_weight,
            "val_pr_auc": float(average_precision_score(y_val, val_scores)),
            "val_f1": float(val_f1),
            "threshold": float(threshold),
            "best_iteration": int(model.best_iteration_ or iterations),
            "seconds": round(time.perf_counter() - started, 2),
            "prediction_file": str(prediction_path),
            **metrics,
        }
        records.append(record)
        print(json.dumps(record), flush=True)
        del model, val_scores, test_scores

    raw = pd.DataFrame(records)
    raw.to_csv(out / "catboost_m1_metrics_by_seed.csv", index=False)
    aggregated = aggregate_seed_metrics(raw.to_dict(orient="records"))
    summary = {
        "protocol": "Full chronological training split; native low-cardinality categories; class weight sqrt(negative/positive); threshold selected on validation.",
        "feature_groups": m1_groups,
        "categorical_columns": list(cat_cols),
        "parameters": {
            "iterations": iterations,
            "depth": depth,
            "learning_rate": learning_rate,
            "positive_class_weight": positive_weight,
            "early_stopping_rounds": early_stopping,
        },
        "seed_results": records,
        "aggregate": aggregated.to_dict(orient="records"),
    }
    (out / "catboost_m1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nCatBoost M1 seed summary:", flush=True)
    print(aggregated.to_string(index=False, float_format=lambda value: f"{value:.6f}"), flush=True)


if __name__ == "__main__":
    main()
