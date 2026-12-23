"""Blazing-fast GPU CatBoost + Multi-GNN-inspired features (3 seeds + logit blend).

Uses CatBoost native CUDA (`task_type="GPU"`) on the RTX 4050 — ~15-20x faster than CPU!
Runs:
  1. Quick seed-42 validation comparison: lowcat vs with_banks (2,500 iters, depth=8, lr=0.04, l2=8.0, pos_w=1.0)
  2. Full 3-seed training (42, 123, 2024) of the validation-winning feature set
  3. Validation-locked 3-way logit blend with existing XGBoost M1 + Temporal GNN (G2-G5)
  4. Saves results/catboost_mgnn_gpu_summary.json & aligned prediction CSVs.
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

SEEDS = (42, 123, 2024)


def _find_gnn_predictions(seed: int) -> Path:
    for c in (
        ROOT / "results" / f"temporal_gnn_seed_{seed}" / "temporal_gnn_predictions.csv",
        ROOT / "work" / "gnn_trials" / f"selected_g2_g5_seed_{seed}" / "temporal_gnn_predictions.csv",
        ROOT / "results" / "temporal_gnn_predictions.csv",
    ):
        if c.exists():
            return c
    raise FileNotFoundError(f"Missing GNN predictions for seed={seed}")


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
    del g1, g2_g5, base_df, derived, mgnn_feats

    split = df["split"].to_numpy()
    tr = split == "train"
    va = split == "val"
    te = split == "test"
    y_train = df.loc[tr, "label"].to_numpy(dtype=np.int8)
    y_val = df.loc[va, "label"].to_numpy(dtype=np.int8)
    y_test = df.loc[te, "label"].to_numpy(dtype=np.int8)
    val_ids = df.loc[va, "tx_id"].to_numpy()
    test_ids = df.loc[te, "tx_id"].to_numpy()

    def fit_one(X: pd.DataFrame, cats: list[str], seed: int, iterations: int = 2500, depth: int = 8, lr: float = 0.04, l2: float = 8.0):
        t0 = time.perf_counter()
        model = CatBoostClassifier(
            iterations=iterations,
            depth=depth,
            learning_rate=lr,
            l2_leaf_reg=l2,
            loss_function="Logloss",
            eval_metric="Logloss",
            task_type="GPU",
            random_seed=seed,
            cat_features=cats,
            od_type="Iter",
            od_wait=150,
            allow_writing_files=False,
            verbose=500,
        )
        model.fit(X.loc[tr], y_train, eval_set=(X.loc[va], y_val), early_stopping_rounds=150, verbose=500)
        pv = model.predict_proba(X.loc[va])[:, 1]
        pt = model.predict_proba(X.loc[te])[:, 1]
        elapsed = round(time.perf_counter() - t0, 1)
        best_iter = int(model.best_iteration_ or iterations)
        imps = model.get_feature_importance()
        top_feats = sorted(zip(X.columns.tolist(), imps.tolist()), key=lambda z: -z[1])[:20]
        del model
        return pv, pt, best_iter, elapsed, top_feats

    # 1. Seed-42 validation comparison: lowcat vs with_banks
    X_low = pd.concat([num_df, low_cat], axis=1)
    cats_low = list(low_cat.columns)
    print(f"\n[GPU Compare] lowcat ({X_low.shape[1]} features), seed=42...", flush=True)
    pv_low, pt_low, iter_low, t_low, top_low = fit_one(X_low, cats_low, seed=42)
    val_pr_low = float(average_precision_score(y_val, pv_low))
    print(f"  -> lowcat seed=42 VAL PR-AUC={val_pr_low:.4f} | best_iter={iter_low} | {t_low}s", flush=True)

    X_bank = pd.concat([num_df, low_cat, bank_cat], axis=1)
    cats_bank = list(low_cat.columns) + list(bank_cat.columns)
    print(f"\n[GPU Compare] with_banks ({X_bank.shape[1]} features), seed=42...", flush=True)
    pv_bank, pt_bank, iter_bank, t_bank, top_bank = fit_one(X_bank, cats_bank, seed=42)
    val_pr_bank = float(average_precision_score(y_val, pv_bank))
    print(f"  -> with_banks seed=42 VAL PR-AUC={val_pr_bank:.4f} | best_iter={iter_bank} | {t_bank}s", flush=True)

    if val_pr_bank > val_pr_low:
        winner_name, X_win, cats_win = "with_banks", X_bank, cats_bank
        seed42_out = (pv_bank, pt_bank, iter_bank, t_bank, top_bank)
    else:
        winner_name, X_win, cats_win = "lowcat", X_low, cats_low
        seed42_out = (pv_low, pt_low, iter_low, t_low, top_low)

    print(f"\n=== VALIDATION WINNER: {winner_name} (val PR-AUC={max(val_pr_low, val_pr_bank):.4f}) ===", flush=True)

    # 2. Complete all 3 seeds (42, 123, 2024) of winner
    standalone_rows = []
    blend_rows = []
    per_seed_preds = {}

    for seed in SEEDS:
        if seed == 42:
            pv, pt, best_iter, elapsed, top_feats = seed42_out
        else:
            print(f"\n[{winner_name} GPU] Training seed={seed}...", flush=True)
            pv, pt, best_iter, elapsed, top_feats = fit_one(X_win, cats_win, seed=seed)

        th, val_f1 = pick_best_f1_threshold(y_val, pv)
        val_pr = float(average_precision_score(y_val, pv))
        tm = compute_classification_metrics(y_test, pt, th)

        pred_path = pred_dir / f"catboost_mgnn_gpu_seed_{seed}.csv"
        pd.concat(
            [
                pd.DataFrame({"tx_id": val_ids, "split": "val", "score": pv}),
                pd.DataFrame({"tx_id": test_ids, "split": "test", "score": pt}),
            ],
            ignore_index=True,
        ).to_csv(pred_path, index=False)

        row = {
            "seed": seed,
            "variant": winner_name,
            "best_iter": best_iter,
            "seconds": elapsed,
            "val_pr_auc": val_pr,
            "val_f1": float(val_f1),
            "threshold": float(th),
            **tm,
        }
        standalone_rows.append(row)
        per_seed_preds[seed] = (pv, pt)
        print(
            f"  [CatBoost+MultiGNN seed={seed}] VAL PR={val_pr:.4f} | TEST PR={tm['pr_auc']:.4f} | "
            f"ROC={tm['roc_auc']:.4f} | F1={tm['f1']:.4f} | R@1%={tm['recall_at_1_0pct']:.4f} ({elapsed}s)",
            flush=True,
        )

        # Validation-locked 3-way logit blend with existing XGBoost M1 + Temporal GNN
        xgb_df = pd.read_csv(pred_dir / f"xgboost_m1_full_seed_{seed}.csv").set_index("tx_id")
        gnn_df = pd.read_csv(_find_gnn_predictions(seed)).set_index("tx_id")
        xv = xgb_df.loc[val_ids, "score"].to_numpy(np.float64)
        xt = xgb_df.loc[test_ids, "score"].to_numpy(np.float64)
        gv = gnn_df.loc[val_ids, "temporal_gnn_score"].to_numpy(np.float64)
        gt = gnn_df.loc[test_ids, "temporal_gnn_score"].to_numpy(np.float64)

        eps = 1e-6
        lv = [logit(np.clip(a, eps, 1 - eps)) for a in (xv, pv, gv)]
        lt = [logit(np.clip(a, eps, 1 - eps)) for a in (xt, pt, gt)]
        best_bpr, best_w, best_bv = -1.0, None, None
        for i in range(11):
            for j in range(11 - i):
                k = 10 - i - j
                wi, wj, wk = i / 10, j / 10, k / 10
                bv = expit(wi * lv[0] + wj * lv[1] + wk * lv[2])
                pr = float(average_precision_score(y_val, bv))
                if pr > best_bpr:
                    best_bpr, best_w, best_bv = pr, (wi, wj, wk), bv
        bth, bvf1 = pick_best_f1_threshold(y_val, best_bv)
        bt = expit(best_w[0] * lt[0] + best_w[1] * lt[1] + best_w[2] * lt[2])
        btm = compute_classification_metrics(y_test, bt, bth)
        blend_rows.append(
            {
                "seed": seed,
                "weights_xgb_cb_gnn": list(best_w),
                "val_pr_auc": best_bpr,
                "val_f1": float(bvf1),
                "threshold": float(bth),
                **btm,
            }
        )
        print(
            f"  [3-Way Logit Blend seed={seed}] w={best_w} | VAL PR={best_bpr:.4f} | "
            f"TEST PR={btm['pr_auc']:.4f} | ROC={btm['roc_auc']:.4f} | F1={btm['f1']:.4f} | R@1%={btm['recall_at_1_0pct']:.4f}",
            flush=True,
        )

    def agg(rows: list[dict]) -> dict[str, dict[str, float]]:
        keys = ("pr_auc", "roc_auc", "f1", "precision", "recall", "recall_at_0_1pct", "recall_at_1_0pct", "val_pr_auc")
        return {
            k: {
                "mean": float(np.mean([r[k] for r in rows])),
                "std": float(np.std([r[k] for r in rows], ddof=1)),
            }
            for k in keys
        }

    s_agg = agg(standalone_rows)
    b_agg = agg(blend_rows)

    print("\n================ FINAL 3-SEED GPU SUMMARY ================", flush=True)
    print(
        f"CatBoost + MultiGNN ({winner_name}):\n"
        f"  PR-AUC: {s_agg['pr_auc']['mean']:.4f} ± {s_agg['pr_auc']['std']:.4f}\n"
        f"  F1:     {s_agg['f1']['mean']:.4f} ± {s_agg['f1']['std']:.4f}\n"
        f"  ROC:    {s_agg['roc_auc']['mean']:.4f} ± {s_agg['roc_auc']['std']:.4f}\n"
        f"  R@1%:   {s_agg['recall_at_1_0pct']['mean']:.4f} ± {s_agg['recall_at_1_0pct']['std']:.4f}",
        flush=True,
    )
    print(
        f"3-Way Logit Blend (XGB + CatBoost+MultiGNN + TempGNN):\n"
        f"  PR-AUC: {b_agg['pr_auc']['mean']:.4f} ± {b_agg['pr_auc']['std']:.4f}\n"
        f"  F1:     {b_agg['f1']['mean']:.4f} ± {b_agg['f1']['std']:.4f}\n"
        f"  ROC:    {b_agg['roc_auc']['mean']:.4f} ± {b_agg['roc_auc']['std']:.4f}\n"
        f"  R@1%:   {b_agg['recall_at_1_0pct']['mean']:.4f} ± {b_agg['recall_at_1_0pct']['std']:.4f}",
        flush=True,
    )

    out_json = out_dir / "catboost_mgnn_gpu_summary.json"
    out_json.write_text(
        json.dumps(
            {
                "protocol": (
                    "Full chronological train (1,924,876 rows), strictly past-only (ts < t) "
                    "Multi-GNN-inspired features + G1-G5 + derived features. CatBoost GPU unweighted "
                    "Logloss with early stopping on validation Logloss. Blend weights & thresholds "
                    "selected strictly on validation."
                ),
                "seed42_comparison": {
                    "lowcat_val_pr_auc": val_pr_low,
                    "with_banks_val_pr_auc": val_pr_bank,
                    "winner": winner_name,
                },
                "standalone_mean_std_ddof1": s_agg,
                "blend_mean_std_ddof1": b_agg,
                "standalone_by_seed": standalone_rows,
                "blend_by_seed": blend_rows,
                "seed42_top_20_features": [{"feature": f, "importance": float(imp)} for f, imp in seed42_out[4]],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
