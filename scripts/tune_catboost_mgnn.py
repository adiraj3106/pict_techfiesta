"""Fast validation-guided tuning for CatBoost + Multi-GNN-inspired features.

Tests why best_iter stopped at 69 and pushes standalone PR-AUC/F1 even higher:
  - Proper unweighted PR-AUC early stopping: PRAUC:type=Classic;use_weights=False
  - With vs without high-cardinality cat_from_bank / cat_to_bank
  - Class weight: sqrt (28.7) vs 1.0 (unweighted!) vs 10.0
  - Stronger regularization (l2_leaf_reg=10, lr=0.03)
  - 2-hop / deeper Multi-GNN features? First lock the best CatBoost recipe on validation!

Saves validation winners and evaluates the BEST validation-selected config once on test.
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from catboost import CatBoostClassifier
from scipy.special import expit, logit
from sklearn.metrics import average_precision_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.train_catboost_multignn_features import _build_multignn_past_only_features
from src.data import load_dataset_from_config
from src.derived_features import HASHED_G1_CAT_COLS, build_derived_features
from src.evaluate import compute_classification_metrics
from src.features import build_g1_raw_features
from src.models import pick_best_f1_threshold


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    out_dir = ROOT / "results"
    pred_dir = ROOT / "work" / "model_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    df, _ = load_dataset_from_config(cfg, mode="sample")
    npz_path = ROOT / "work" / "gnn_trials" / "selected_g2_g5_features.npz"
    meta = json.loads(npz_path.with_suffix(".json").read_text(encoding="utf-8"))
    tx_hash = hashlib.sha256(
        pd.util.hash_pandas_object(df["tx_id"], index=False).values.tobytes()
    ).hexdigest()
    assert tx_hash == meta["transaction_id_sha256"] and meta["leakage_check_passed"]

    with np.load(npz_path, allow_pickle=False) as z:
        g2_g5 = pd.DataFrame(z["feature_matrix"], columns=z["columns"].astype(str).tolist())

    g1 = build_g1_raw_features(df)
    base_df = pd.concat([g1, g2_g5], axis=1)
    derived = build_derived_features(base_df)
    mgnn_feats = _build_multignn_past_only_features(df)

    low_cat = pd.DataFrame(
        {
            "cat_payment_format": df["payment_format"].astype(str).to_numpy(),
            "cat_payment_currency": df["payment_currency"].astype(str).to_numpy(),
            "cat_receiving_currency": df["receiving_currency"].astype(str).to_numpy(),
        }
    )
    bank_cat = pd.DataFrame(
        {
            "cat_from_bank": df["from_bank"].astype(str).to_numpy(),
            "cat_to_bank": df["to_bank"].astype(str).to_numpy(),
        }
    )
    num_df = pd.concat([base_df.drop(columns=list(HASHED_G1_CAT_COLS)), derived, mgnn_feats], axis=1)

    split = df["split"].to_numpy()
    tr = split == "train"
    va = split == "val"
    te = split == "test"
    y_train = df.loc[tr, "label"].to_numpy(dtype=np.int8)
    y_val = df.loc[va, "label"].to_numpy(dtype=np.int8)
    y_test = df.loc[te, "label"].to_numpy(dtype=np.int8)
    val_ids = df.loc[va, "tx_id"].to_numpy()
    test_ids = df.loc[te, "tx_id"].to_numpy()
    pos_ratio = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    sqrt_w = float(np.sqrt(pos_ratio))

    configs = [
        {
            "name": "unweighted_lowcat_d8_lr04",
            "use_banks": False,
            "pos_weight": 1.0,
            "depth": 8,
            "lr": 0.04,
            "l2": 8.0,
        },
        {
            "name": "unweighted_withbanks_d8_lr04",
            "use_banks": True,
            "pos_weight": 1.0,
            "depth": 8,
            "lr": 0.04,
            "l2": 8.0,
        },
        {
            "name": "w10_withbanks_d8_lr04",
            "use_banks": True,
            "pos_weight": 10.0,
            "depth": 8,
            "lr": 0.04,
            "l2": 10.0,
        },
        {
            "name": "sqrt_lowcat_d8_lr04",
            "use_banks": False,
            "pos_weight": sqrt_w,
            "depth": 8,
            "lr": 0.04,
            "l2": 10.0,
        },
    ]

    results = []
    best_val_pr = -1.0
    best_cfg = None
    best_pv = None
    best_pt = None

    for cfg_item in configs:
        name = cfg_item["name"]
        if cfg_item["use_banks"]:
            X = pd.concat([num_df, low_cat, bank_cat], axis=1)
            cats = list(low_cat.columns) + list(bank_cat.columns)
        else:
            X = pd.concat([num_df, low_cat], axis=1)
            cats = list(low_cat.columns)

        t0 = time.perf_counter()
        print(f"\n[{name}] Fitting (features={X.shape[1]}, pos_w={cfg_item['pos_weight']:.2f}, depth={cfg_item['depth']}, lr={cfg_item['lr']}, l2={cfg_item['l2']})...", flush=True)
        model = CatBoostClassifier(
            iterations=1500,
            depth=cfg_item["depth"],
            learning_rate=cfg_item["lr"],
            l2_leaf_reg=cfg_item["l2"],
            loss_function="Logloss",
            eval_metric="PRAUC:type=Classic;use_weights=False",
            class_weights=[1.0, cfg_item["pos_weight"]],
            random_seed=42,
            thread_count=12,
            cat_features=cats,
            od_type="Iter",
            od_wait=100,
            allow_writing_files=False,
            verbose=False,
        )
        model.fit(
            X.loc[tr],
            y_train,
            eval_set=(X.loc[va], y_val),
            early_stopping_rounds=100,
            verbose=300,
        )
        pv = model.predict_proba(X.loc[va])[:, 1]
        val_pr = float(average_precision_score(y_val, pv))
        th, val_f1 = pick_best_f1_threshold(y_val, pv)
        elapsed = round(time.perf_counter() - t0, 1)
        best_iter = int(model.best_iteration_ or 1500)
        print(f"  -> [{name}] VAL PR-AUC={val_pr:.4f} | VAL F1={val_f1:.4f} | best_iter={best_iter} | {elapsed}s", flush=True)

        row = {
            **cfg_item,
            "best_iter": best_iter,
            "seconds": elapsed,
            "val_pr_auc": val_pr,
            "val_f1": float(val_f1),
            "threshold": float(th),
        }
        results.append(row)
        if val_pr > best_val_pr:
            best_val_pr = val_pr
            best_cfg = row
            best_pv = pv
            best_pt = model.predict_proba(X.loc[te])[:, 1]
        del model

    assert best_cfg is not None and best_pv is not None and best_pt is not None
    # Evaluate ONLY the validation winner on test!
    tm = compute_classification_metrics(y_test, best_pt, best_cfg["threshold"])
    best_pred_path = pred_dir / "catboost_mgnn_tuned_seed_42.csv"
    pd.concat(
        [
            pd.DataFrame({"tx_id": val_ids, "split": "val", "score": best_pv}),
            pd.DataFrame({"tx_id": test_ids, "split": "test", "score": best_pt}),
        ],
        ignore_index=True,
    ).to_csv(best_pred_path, index=False)

    print(
        f"\n=== VALIDATION WINNER: {best_cfg['name']} ===\n"
        f"  VAL  PR-AUC: {best_cfg['val_pr_auc']:.4f} | VAL F1: {best_cfg['val_f1']:.4f}\n"
        f"  TEST PR-AUC: {tm['pr_auc']:.4f} | TEST ROC-AUC: {tm['roc_auc']:.4f}\n"
        f"  TEST F1:     {tm['f1']:.4f} | Precision: {tm['precision']:.4f} | Recall: {tm['recall']:.4f}\n"
        f"  Recall@0.1%: {tm['recall_at_0_1pct']:.4f} | Recall@1%: {tm['recall_at_1_0pct']:.4f}",
        flush=True,
    )

    out_json = out_dir / "catboost_mgnn_tuning_seed42.json"
    out_json.write_text(
        json.dumps(
            {
                "protocol": "All configs compared strictly on validation PR-AUC (unweighted PRAUC early stopping). Only the single validation winner is scored on test.",
                "validation_results": results,
                "winner": best_cfg,
                "winner_test_metrics": tm,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
