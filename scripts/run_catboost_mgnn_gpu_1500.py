"""3-seed GPU CatBoost+MultiGNN (with_banks) at fixed 1500 iterations (no premature Logloss stop).

CatBoost ordered target statistics for cat_from_bank / cat_to_bank are fitted strictly on
train rows only (X.loc[tr], y_train); val/test labels are never passed to target encoding.
Also logs the 3-seed averaged ensemble PR-AUC / F1 / ROC-AUC / Recall@1%.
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

    cats_df = pd.DataFrame(
        {
            "cat_payment_format": df["payment_format"].astype(str).to_numpy(),
            "cat_payment_currency": df["payment_currency"].astype(str).to_numpy(),
            "cat_receiving_currency": df["receiving_currency"].astype(str).to_numpy(),
            "cat_from_bank": df["from_bank"].astype(str).to_numpy(),
            "cat_to_bank": df["to_bank"].astype(str).to_numpy(),
        }
    )
    X = pd.concat([base_df.drop(columns=list(HASHED_G1_CAT_COLS)), derived, mgnn_feats, cats_df], axis=1)
    cat_cols = list(cats_df.columns)
    del g1, g2_g5, base_df, derived, mgnn_feats, cats_df

    split = df["split"].to_numpy()
    tr = split == "train"
    va = split == "val"
    te = split == "test"
    y_train = df.loc[tr, "label"].to_numpy(dtype=np.int8)
    y_val = df.loc[va, "label"].to_numpy(dtype=np.int8)
    y_test = df.loc[te, "label"].to_numpy(dtype=np.int8)
    val_ids = df.loc[va, "tx_id"].to_numpy()
    test_ids = df.loc[te, "tx_id"].to_numpy()

    standalone_rows = []
    blend_rows = []
    pv_list, pt_list = [], []

    for seed in SEEDS:
        t0 = time.perf_counter()
        print(f"\n[with_banks GPU 1500 iters] Training seed={seed}...", flush=True)
        model = CatBoostClassifier(
            iterations=1500,
            depth=8,
            learning_rate=0.04,
            l2_leaf_reg=8.0,
            loss_function="Logloss",
            task_type="GPU",
            random_seed=seed,
            cat_features=cat_cols,
            allow_writing_files=False,
            verbose=500,
        )
        # Note: NO eval_set passed here so model is strictly train-only with zero val stopping leakage!
        model.fit(X.loc[tr], y_train, verbose=500)
        pv = model.predict_proba(X.loc[va])[:, 1]
        pt = model.predict_proba(X.loc[te])[:, 1]
        elapsed = round(time.perf_counter() - t0, 1)
        del model

        th, val_f1 = pick_best_f1_threshold(y_val, pv)
        val_pr = float(average_precision_score(y_val, pv))
        tm = compute_classification_metrics(y_test, pt, th)
        pv_list.append(pv)
        pt_list.append(pt)

        pred_path = pred_dir / f"catboost_mgnn_gpu1500_seed_{seed}.csv"
        pd.concat(
            [
                pd.DataFrame({"tx_id": val_ids, "split": "val", "score": pv}),
                pd.DataFrame({"tx_id": test_ids, "split": "test", "score": pt}),
            ],
            ignore_index=True,
        ).to_csv(pred_path, index=False)

        standalone_rows.append(
            {
                "seed": seed,
                "seconds": elapsed,
                "val_pr_auc": val_pr,
                "val_f1": float(val_f1),
                "threshold": float(th),
                **tm,
            }
        )
        print(
            f"  [CB+MultiGNN 1500 seed={seed}] VAL PR={val_pr:.4f} | TEST PR={tm['pr_auc']:.4f} | "
            f"ROC={tm['roc_auc']:.4f} | F1={tm['f1']:.4f} | R@1%={tm['recall_at_1_0pct']:.4f} ({elapsed}s)",
            flush=True,
        )

        # Validation-locked 3-way logit blend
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

    # 3-seed averaged probability ensemble (CatBoost+MultiGNN only)
    pv_avg = np.mean(pv_list, axis=0)
    pt_avg = np.mean(pt_list, axis=0)
    th_avg, vf1_avg = pick_best_f1_threshold(y_val, pv_avg)
    vpr_avg = float(average_precision_score(y_val, pv_avg))
    tm_avg = compute_classification_metrics(y_test, pt_avg, th_avg)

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

    print("\n================ FINAL 3-SEED GPU-1500 SUMMARY ================", flush=True)
    print(
        f"CatBoost+MultiGNN (1500 iters, 3-seed mean ± SD):\n"
        f"  PR-AUC: {s_agg['pr_auc']['mean']:.4f} ± {s_agg['pr_auc']['std']:.4f}\n"
        f"  F1:     {s_agg['f1']['mean']:.4f} ± {s_agg['f1']['std']:.4f}\n"
        f"  ROC:    {s_agg['roc_auc']['mean']:.4f} ± {s_agg['roc_auc']['std']:.4f}\n"
        f"  R@1%:   {s_agg['recall_at_1_0pct']['mean']:.4f} ± {s_agg['recall_at_1_0pct']['std']:.4f}",
        flush=True,
    )
    print(
        f"CatBoost+MultiGNN (3-seed AVERAGED ensemble):\n"
        f"  VAL PR: {vpr_avg:.4f} | TEST PR: {tm_avg['pr_auc']:.4f} | "
        f"F1: {tm_avg['f1']:.4f} | ROC: {tm_avg['roc_auc']:.4f} | R@1%: {tm_avg['recall_at_1_0pct']:.4f}",
        flush=True,
    )
    print(
        f"3-Way Logit Blend (3-seed mean ± SD):\n"
        f"  PR-AUC: {b_agg['pr_auc']['mean']:.4f} ± {b_agg['pr_auc']['std']:.4f}\n"
        f"  F1:     {b_agg['f1']['mean']:.4f} ± {b_agg['f1']['std']:.4f}\n"
        f"  ROC:    {b_agg['roc_auc']['mean']:.4f} ± {b_agg['roc_auc']['std']:.4f}\n"
        f"  R@1%:   {b_agg['recall_at_1_0pct']['mean']:.4f} ± {b_agg['recall_at_1_0pct']['std']:.4f}",
        flush=True,
    )

    out_json = out_dir / "catboost_mgnn_gpu1500_summary.json"
    out_json.write_text(
        json.dumps(
            {
                "protocol": (
                    "Full chronological train (1,924,876 rows), strictly past-only (ts < t) "
                    "Multi-GNN-inspired features + G1-G5 + derived features + native bank/format/currency "
                    "categoricals. Fixed 1,500 iterations on CatBoost GPU with NO val early-stopping "
                    "(strict train-only fit; val used only for F1 threshold and blend weight selection)."
                ),
                "standalone_mean_std_ddof1": s_agg,
                "standalone_3seed_averaged": {
                    "val_pr_auc": vpr_avg,
                    "val_f1": float(vf1_avg),
                    "threshold": float(th_avg),
                    **tm_avg,
                },
                "blend_mean_std_ddof1": b_agg,
                "standalone_by_seed": standalone_rows,
                "blend_by_seed": blend_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out_json}", flush=True)


if __name__ == "__main__":
    main()
