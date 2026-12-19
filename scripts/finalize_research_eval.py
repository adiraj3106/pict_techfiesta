"""Finalize multi-seed CatBoost M1, full-training XGBoost M1, hybrid blend comparison, and bootstrap CIs.

Reuses any existing prediction CSVs under work/model_predictions/ so completed seeds are not retrained.
All blend weights and decision thresholds are selected strictly on the validation split; test labels are
only evaluated after validation choices are locked.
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
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_dataset_from_config
from src.evaluate import aggregate_seed_metrics, compute_classification_metrics
from src.features import build_g1_raw_features
from src.models import pick_best_f1_threshold

SEEDS = (42, 123, 2024)
RAW_CAT_COLS = ("cat_payment_format", "cat_payment_currency", "cat_receiving_currency")
HASHED_CAT_COLS = (
    "g1_payment_format_code",
    "g1_payment_currency_code",
    "g1_receiving_currency_code",
)


def _load_aligned_scores(path: Path, column: str, val_ids: np.ndarray, test_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    frame = pd.read_csv(path)
    if frame["tx_id"].duplicated().any():
        raise ValueError(f"Duplicate tx_id values in {path}")
    indexed = frame.set_index("tx_id")
    pv = indexed.loc[val_ids, column].to_numpy(dtype=np.float64)
    pt = indexed.loc[test_ids, column].to_numpy(dtype=np.float64)
    return pv, pt


def _save_predictions(path: Path, val_ids: np.ndarray, val_scores: np.ndarray, test_ids: np.ndarray, test_scores: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(
        [
            pd.DataFrame({"tx_id": val_ids, "split": "val", "score": val_scores}),
            pd.DataFrame({"tx_id": test_ids, "split": "test", "score": test_scores}),
        ],
        ignore_index=True,
    ).to_csv(path, index=False)


def _transform_scores(scores: dict[str, np.ndarray], mode: str) -> dict[str, np.ndarray]:
    if mode == "linear":
        return {k: np.asarray(v, dtype=np.float64) for k, v in scores.items()}
    if mode == "logit":
        eps = 1e-6
        return {k: logit(np.clip(np.asarray(v, dtype=np.float64), eps, 1.0 - eps)) for k, v in scores.items()}
    if mode == "rank":
        return {k: rankdata(np.asarray(v, dtype=np.float64), method="average") / float(len(v)) for k, v in scores.items()}
    raise ValueError(f"Unknown blend mode: {mode}")


def _simplex_grid(n_models: int, step: float = 0.1) -> list[tuple[float, ...]]:
    steps = int(round(1.0 / step))
    combos: list[tuple[float, ...]] = []
    if n_models == 3:
        for i in range(steps + 1):
            for j in range(steps + 1 - i):
                k = steps - i - j
                combos.append((i / steps, j / steps, k / steps))
        return combos
    raise ValueError(f"Unsupported n_models={n_models}")


def _select_blend(
    y_val: np.ndarray,
    val_scores: dict[str, np.ndarray],
    test_scores: dict[str, np.ndarray],
    mode: str,
    step: float = 0.1,
) -> tuple[dict[str, float], float, dict[str, float], np.ndarray, np.ndarray]:
    names = list(val_scores.keys())
    val_t = _transform_scores(val_scores, mode)
    test_t = _transform_scores(test_scores, mode)
    val_mat = np.vstack([val_t[n] for n in names])
    test_mat = np.vstack([test_t[n] for n in names])

    best_pr = -1.0
    best_w = None
    best_val_blend = None
    for w in _simplex_grid(len(names), step=step):
        w_arr = np.asarray(w, dtype=np.float64)
        cand = w_arr @ val_mat
        if mode == "logit":
            cand = expit(cand)
        score = float(average_precision_score(y_val, cand))
        if score > best_pr:
            best_pr = score
            best_w = w_arr
            best_val_blend = cand

    assert best_w is not None and best_val_blend is not None
    threshold, val_f1 = pick_best_f1_threshold(y_val, best_val_blend)
    test_blend = best_w @ test_mat
    if mode == "logit":
        test_blend = expit(test_blend)
    weights = {n: float(w) for n, w in zip(names, best_w)}
    val_info = {"val_pr_auc": best_pr, "val_f1": float(val_f1), "threshold": float(threshold)}
    return weights, float(threshold), val_info, best_val_blend, test_blend


def _recall_at_k(y: np.ndarray, s: np.ndarray, frac: float) -> float:
    pos = int(y.sum())
    if pos == 0:
        return 0.0
    k = max(1, int(round(len(y) * frac)))
    top_idx = np.argpartition(s, -k)[-k:]
    return float(y[top_idx].sum()) / float(pos)


def _paired_bootstrap_ci(
    y: np.ndarray,
    scores_by_name: dict[str, np.ndarray],
    thresholds_by_name: dict[str, float],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    """Stratified-safe paired bootstrap on held-out test set for key metrics & deltas."""
    rng = np.random.default_rng(seed)
    n = len(y)
    names = list(scores_by_name.keys())
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    n_pos, n_neg = len(pos_idx), len(neg_idx)

    metric_samples: dict[str, dict[str, list[float]]] = {
        name: {"pr_auc": [], "roc_auc": [], "f1": [], "recall_at_1_0pct": []}
        for name in names
    }
    deltas = [
        ("catboost", "xgboost"),
        ("catboost", "temporal_gnn"),
        ("blend_best", "catboost"),
        ("blend_best", "xgboost"),
    ]
    deltas = [(a, b) for a, b in deltas if a in scores_by_name and b in scores_by_name]
    delta_samples: dict[str, dict[str, list[float]]] = {
        f"{a}_minus_{b}": {"pr_auc": [], "roc_auc": [], "f1": [], "recall_at_1_0pct": []}
        for a, b in deltas
    }

    for _ in range(n_boot):
        # Stratified bootstrap preserves exact positive count so PR-AUC is well-defined every draw.
        idx_p = rng.choice(pos_idx, size=n_pos, replace=True)
        idx_n = rng.choice(neg_idx, size=n_neg, replace=True)
        idx = np.concatenate([idx_p, idx_n])
        yb = y[idx]
        cur: dict[str, dict[str, float]] = {}
        for name in names:
            sb = scores_by_name[name][idx]
            th = thresholds_by_name[name]
            m = {
                "pr_auc": float(average_precision_score(yb, sb)),
                "roc_auc": float(roc_auc_score(yb, sb)),
                "f1": float(f1_score(yb, sb >= th, zero_division=0)),
                "recall_at_1_0pct": _recall_at_k(yb, sb, 0.01),
            }
            cur[name] = m
            for k, v in m.items():
                metric_samples[name][k].append(v)
        for a, b in deltas:
            key = f"{a}_minus_{b}"
            for k in ("pr_auc", "roc_auc", "f1", "recall_at_1_0pct"):
                delta_samples[key][k].append(cur[a][k] - cur[b][k])

    def summarize(arr: list[float]) -> dict[str, float]:
        a = np.asarray(arr, dtype=np.float64)
        return {
            "mean": float(a.mean()),
            "ci95_low": float(np.percentile(a, 2.5)),
            "ci95_high": float(np.percentile(a, 97.5)),
        }

    return {
        "n_boot": n_boot,
        "n_test": int(n),
        "n_positives": int(n_pos),
        "stratified": True,
        "models": {
            name: {k: summarize(vals) for k, vals in metrics.items()}
            for name, metrics in metric_samples.items()
        },
        "deltas": {
            key: {k: summarize(vals) for k, vals in metrics.items()}
            for key, metrics in delta_samples.items()
        },
    }


def _find_gnn_predictions(seed: int) -> Path:
    candidates = [
        ROOT / "results" / f"temporal_gnn_seed_{seed}" / "temporal_gnn_predictions.csv",
        ROOT / "work" / "gnn_trials" / f"selected_g2_g5_seed_{seed}" / "temporal_gnn_predictions.csv",
    ]
    if seed == 42:
        candidates.append(ROOT / "results" / "temporal_gnn_predictions.csv")
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(f"Could not find temporal GNN predictions for seed={seed}")


def main() -> None:
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    out_dir = ROOT / "results"
    pred_dir = ROOT / "work" / "model_predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    print("Loading HI-Small sample window (Sep 3-10, 2022)...", flush=True)
    df, _ = load_dataset_from_config(cfg, mode="sample")
    npz_path = ROOT / "work" / "gnn_trials" / "selected_g2_g5_features.npz"
    meta = json.loads(npz_path.with_suffix(".json").read_text(encoding="utf-8"))
    tx_hash = hashlib.sha256(
        pd.util.hash_pandas_object(df["tx_id"], index=False).values.tobytes()
    ).hexdigest()
    assert tx_hash == meta["transaction_id_sha256"], "Feature NPZ tx_id hash mismatch!"
    assert meta["leakage_check_passed"], "Feature NPZ did not pass leakage check!"

    with np.load(npz_path, allow_pickle=False) as z:
        g2_g5 = pd.DataFrame(z["feature_matrix"], columns=z["columns"].astype(str).tolist())

    g1 = build_g1_raw_features(df)
    raw_cat = pd.DataFrame(
        {
            "cat_payment_format": df["payment_format"].astype(str).to_numpy(),
            "cat_payment_currency": df["payment_currency"].astype(str).to_numpy(),
            "cat_receiving_currency": df["receiving_currency"].astype(str).to_numpy(),
        }
    )

    # Exact column ordering matching train_catboost_cached.py:
    X_cb = pd.concat([g1.drop(columns=list(HASHED_CAT_COLS)), g2_g5, raw_cat], axis=1)
    # Full G1-G5 numeric matrix for XGBoost:
    X_xgb = pd.concat([g1, g2_g5], axis=1)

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
    sqrt_weight = float(np.sqrt(pos_ratio))
    print(f"Split sizes: train={int(tr.sum()):,}, val={int(va.sum()):,}, test={int(te.sum()):,}", flush=True)
    print(f"pos_ratio={pos_ratio:.4f}, sqrt_weight={sqrt_weight:.4f}", flush=True)

    # ------------------------------------------------------------------
    # Step 1: CatBoost M1 (3 seeds; reuse existing prediction CSVs)
    # ------------------------------------------------------------------
    cb_records = []
    cb_scores: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for seed in SEEDS:
        cb_path = pred_dir / f"catboost_m1_seed_{seed}.csv"
        if cb_path.exists():
            print(f"[CatBoost seed={seed}] Reusing existing {cb_path.name}", flush=True)
            pv, pt = _load_aligned_scores(cb_path, "score", val_ids, test_ids)
            elapsed = 0.0
            best_iter = None
        else:
            t0 = time.perf_counter()
            print(f"[CatBoost seed={seed}] Fitting on all {int(tr.sum()):,} rows (depth=8, lr=0.04, sqrt weight)...", flush=True)
            model = CatBoostClassifier(
                iterations=800,
                depth=8,
                learning_rate=0.04,
                loss_function="Logloss",
                eval_metric="PRAUC",
                class_weights=[1.0, sqrt_weight],
                random_seed=seed,
                thread_count=8,
                cat_features=list(RAW_CAT_COLS),
                od_type="Iter",
                od_wait=60,
                allow_writing_files=False,
                verbose=False,
            )
            model.fit(
                X_cb.loc[tr],
                y_train,
                eval_set=(X_cb.loc[va], y_val),
                early_stopping_rounds=60,
                verbose=200,
            )
            pv = model.predict_proba(X_cb.loc[va])[:, 1]
            pt = model.predict_proba(X_cb.loc[te])[:, 1]
            best_iter = int(model.best_iteration_ or 800)
            elapsed = round(time.perf_counter() - t0, 1)
            _save_predictions(cb_path, val_ids, pv, test_ids, pt)
            print(f"[CatBoost seed={seed}] Saved {cb_path.name} in {elapsed}s (best_iter={best_iter})", flush=True)
            del model

        th, val_f1 = pick_best_f1_threshold(y_val, pv)
        val_pr = float(average_precision_score(y_val, pv))
        tm = compute_classification_metrics(y_test, pt, th)
        rec = {
            "model": "CatBoost_M1_raw_cats",
            "seed": seed,
            "val_pr_auc": val_pr,
            "val_f1": float(val_f1),
            "threshold": float(th),
            "best_iteration": best_iter,
            "fit_seconds": elapsed,
            **tm,
        }
        cb_records.append(rec)
        cb_scores[seed] = (pv, pt)
        print(
            f"[CatBoost seed={seed}] val_pr={val_pr:.4f} | test_pr={tm['pr_auc']:.4f} "
            f"roc={tm['roc_auc']:.4f} f1={tm['f1']:.4f} R@1%={tm['recall_at_1_0pct']:.4f}",
            flush=True,
        )

    cb_df = pd.DataFrame(cb_records)
    cb_df.to_csv(out_dir / "catboost_m1_metrics_by_seed.csv", index=False)
    cb_agg = {
        k: {"mean": float(cb_df[k].mean()), "std": float(cb_df[k].std(ddof=1))}
        for k in ("pr_auc", "roc_auc", "f1", "precision", "recall", "recall_at_0_1pct", "recall_at_1_0pct", "val_pr_auc")
    }
    cb_summary = {
        "protocol": (
            "Full chronological train (1,924,876 rows); G1-G5 features minus 3 hashed category codes "
            "plus 3 raw low-cardinality categorical columns; sqrt class weights; threshold chosen on "
            "validation by F1; test evaluated once per seed after locking threshold."
        ),
        "n_seeds": len(SEEDS),
        "seeds": list(SEEDS),
        "positive_weight": sqrt_weight,
        "feature_count": int(X_cb.shape[1]),
        "categorical_columns": list(RAW_CAT_COLS),
        "mean_std_ddof1": cb_agg,
        "by_seed": cb_records,
    }
    (out_dir / "catboost_m1_summary.json").write_text(json.dumps(cb_summary, indent=2), encoding="utf-8")
    print("Saved results/catboost_m1_metrics_by_seed.csv and results/catboost_m1_summary.json", flush=True)

    # Free CatBoost matrix before XGBoost fitting
    del X_cb

    # ------------------------------------------------------------------
    # Step 2: Full-training XGBoost M1 (3 seeds; reuse existing CSVs)
    # ------------------------------------------------------------------
    xgb_records = []
    xgb_scores: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for seed in SEEDS:
        xgb_path = pred_dir / f"xgboost_m1_full_seed_{seed}.csv"
        if xgb_path.exists():
            print(f"[XGBoost seed={seed}] Reusing existing {xgb_path.name}", flush=True)
            pv, pt = _load_aligned_scores(xgb_path, "score", val_ids, test_ids)
            elapsed = 0.0
            best_iter = None
        else:
            t0 = time.perf_counter()
            print(f"[XGBoost seed={seed}] Fitting full-train M1 on {int(tr.sum()):,} rows...", flush=True)
            model = XGBClassifier(
                n_estimators=800,
                max_depth=6,
                learning_rate=0.08,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=pos_ratio,
                eval_metric="aucpr",
                early_stopping_rounds=50,
                tree_method="hist",
                random_state=seed,
                n_jobs=8,
            )
            model.fit(
                X_xgb.loc[tr],
                y_train,
                eval_set=[(X_xgb.loc[va], y_val)],
                verbose=False,
            )
            pv = model.predict_proba(X_xgb.loc[va])[:, 1]
            pt = model.predict_proba(X_xgb.loc[te])[:, 1]
            best_iter = int(getattr(model, "best_iteration", 0) or 0)
            elapsed = round(time.perf_counter() - t0, 1)
            _save_predictions(xgb_path, val_ids, pv, test_ids, pt)
            print(f"[XGBoost seed={seed}] Saved {xgb_path.name} in {elapsed}s (best_iter={best_iter})", flush=True)
            del model

        th, val_f1 = pick_best_f1_threshold(y_val, pv)
        val_pr = float(average_precision_score(y_val, pv))
        tm = compute_classification_metrics(y_test, pt, th)
        xgb_records.append(
            {
                "model": "XGBoost_M1_full",
                "seed": seed,
                "val_pr_auc": val_pr,
                "val_f1": float(val_f1),
                "threshold": float(th),
                "best_iteration": best_iter,
                "fit_seconds": elapsed,
                **tm,
            }
        )
        xgb_scores[seed] = (pv, pt)
        print(
            f"[XGBoost seed={seed}] val_pr={val_pr:.4f} | test_pr={tm['pr_auc']:.4f} "
            f"roc={tm['roc_auc']:.4f} f1={tm['f1']:.4f} R@1%={tm['recall_at_1_0pct']:.4f}",
            flush=True,
        )

    del X_xgb

    # ------------------------------------------------------------------
    # Step 3: 3-way hybrid blend comparison (linear vs logit vs rank)
    # ------------------------------------------------------------------
    blend_modes = ("linear", "logit", "rank")
    blend_results: dict[str, list[dict[str, object]]] = {m: [] for m in blend_modes}
    gnn_records = []
    per_seed_test_scores: dict[int, dict[str, np.ndarray]] = {}
    per_seed_thresholds: dict[int, dict[str, float]] = {}

    for seed in SEEDS:
        gnn_path = _find_gnn_predictions(seed)
        gpv, gpt = _load_aligned_scores(gnn_path, "temporal_gnn_score", val_ids, test_ids)
        gth, gvf1 = pick_best_f1_threshold(y_val, gpv)
        gtm = compute_classification_metrics(y_test, gpt, gth)
        gnn_records.append(
            {
                "model": "Temporal_GNN_G2_G5",
                "seed": seed,
                "val_pr_auc": float(average_precision_score(y_val, gpv)),
                "val_f1": float(gvf1),
                "threshold": float(gth),
                **gtm,
            }
        )

        val_map = {"xgboost": xgb_scores[seed][0], "catboost": cb_scores[seed][0], "temporal_gnn": gpv}
        test_map = {"xgboost": xgb_scores[seed][1], "catboost": cb_scores[seed][1], "temporal_gnn": gpt}
        per_seed_test_scores[seed] = dict(test_map)
        per_seed_thresholds[seed] = {
            "xgboost": float(next(r["threshold"] for r in xgb_records if r["seed"] == seed)),
            "catboost": float(next(r["threshold"] for r in cb_records if r["seed"] == seed)),
            "temporal_gnn": float(gth),
        }

        for mode in blend_modes:
            weights, th, val_info, _, test_blend = _select_blend(y_val, val_map, test_map, mode=mode, step=0.1)
            tm = compute_classification_metrics(y_test, test_blend, th)
            blend_results[mode].append(
                {
                    "seed": seed,
                    "mode": mode,
                    "weights": weights,
                    "validation": val_info,
                    "test_metrics": tm,
                }
            )
            if mode == "logit":
                per_seed_test_scores[seed]["blend_logit"] = test_blend
                per_seed_thresholds[seed]["blend_logit"] = float(th)
            elif mode == "linear":
                per_seed_test_scores[seed]["blend_linear"] = test_blend
                per_seed_thresholds[seed]["blend_linear"] = float(th)
            elif mode == "rank":
                per_seed_test_scores[seed]["blend_rank"] = test_blend
                per_seed_thresholds[seed]["blend_rank"] = float(th)
            print(
                f"[Blend {mode:6s} seed={seed}] w={weights} | val_pr={val_info['val_pr_auc']:.4f} "
                f"| test_pr={tm['pr_auc']:.4f} f1={tm['f1']:.4f} R@1%={tm['recall_at_1_0pct']:.4f}",
                flush=True,
            )

    def _agg_test(rows: list[dict[str, object]], nested: bool = False) -> dict[str, dict[str, float]]:
        keys = ("pr_auc", "roc_auc", "f1", "precision", "recall", "recall_at_0_1pct", "recall_at_1_0pct")
        out = {}
        for k in keys:
            vals = np.asarray([r["test_metrics"][k] if nested else r[k] for r in rows], dtype=np.float64)
            out[k] = {"mean": float(vals.mean()), "std": float(vals.std(ddof=1))}
        return out

    # Select best blend mode strictly by mean validation PR-AUC (never test labels)
    mode_val_pr = {
        mode: float(np.mean([r["validation"]["val_pr_auc"] for r in blend_results[mode]]))
        for mode in blend_modes
    }
    best_mode = max(mode_val_pr, key=lambda m: mode_val_pr[m])
    print(f"Best blend mode by mean validation PR-AUC: {best_mode} ({mode_val_pr})", flush=True)

    hybrid_summary = {
        "protocol": (
            "All blend modes (linear probability, logit/log-odds, rank-average) select simplex weights "
            "by validation PR-AUC (grid step 0.1) and threshold by validation F1. Best blend mode is "
            "selected by mean validation PR-AUC across seeds. Test labels evaluated once after lock."
        ),
        "selected_blend_mode_by_validation": best_mode,
        "mean_validation_pr_auc_by_mode": mode_val_pr,
        "standalone_mean_std_ddof1": {
            "xgboost_full": _agg_test(xgb_records),
            "catboost_m1_raw_cats": _agg_test(cb_records),
            "temporal_gnn_g2_g5": _agg_test(gnn_records),
        },
        "blends_mean_std_ddof1": {
            mode: _agg_test(blend_results[mode], nested=True) for mode in blend_modes
        },
        "standalone_by_seed": {
            "xgboost_full": xgb_records,
            "catboost_m1_raw_cats": cb_records,
            "temporal_gnn_g2_g5": gnn_records,
        },
        "blends_by_seed": blend_results,
    }
    (out_dir / "hybrid_blend_comparison.json").write_text(json.dumps(hybrid_summary, indent=2), encoding="utf-8")
    print("Saved results/hybrid_blend_comparison.json", flush=True)

    # ------------------------------------------------------------------
    # Step 4: Paired stratified bootstrap 95% CIs on seed 42 (representative)
    #         and on the 3-seed averaged score rankings
    # ------------------------------------------------------------------
    avg_scores: dict[str, np.ndarray] = {}
    avg_thresholds: dict[str, float] = {}
    for name in ("xgboost", "catboost", "temporal_gnn", f"blend_{best_mode}"):
        out_name = "blend_best" if name.startswith("blend_") else name
        avg_scores[out_name] = np.mean([per_seed_test_scores[s][name] for s in SEEDS], axis=0)
        avg_thresholds[out_name] = float(np.mean([per_seed_thresholds[s][name] for s in SEEDS]))

    print(f"Running stratified paired bootstrap (B=1000) on 3-seed averaged scores (blend_best={best_mode})...", flush=True)
    ci_avg = _paired_bootstrap_ci(y_test, avg_scores, avg_thresholds, n_boot=1000, seed=42)

    s42_scores = {
        "xgboost": per_seed_test_scores[42]["xgboost"],
        "catboost": per_seed_test_scores[42]["catboost"],
        "temporal_gnn": per_seed_test_scores[42]["temporal_gnn"],
        "blend_best": per_seed_test_scores[42][f"blend_{best_mode}"],
    }
    s42_thresholds = {
        "xgboost": per_seed_thresholds[42]["xgboost"],
        "catboost": per_seed_thresholds[42]["catboost"],
        "temporal_gnn": per_seed_thresholds[42]["temporal_gnn"],
        "blend_best": per_seed_thresholds[42][f"blend_{best_mode}"],
    }
    ci_s42 = _paired_bootstrap_ci(y_test, s42_scores, s42_thresholds, n_boot=1000, seed=42)

    ci_payload = {
        "note": (
            "Stratified paired bootstrap (B=1000) on the synthetic HI-Small test split "
            "(641,622 transactions, 826 positive labels). Intervals reflect test-set sampling "
            "uncertainty only, not real-world AML performance."
        ),
        "best_blend_mode": best_mode,
        "three_seed_averaged_scores": ci_avg,
        "seed_42_scores": ci_s42,
    }
    (out_dir / "bootstrap_ci_research.json").write_text(json.dumps(ci_payload, indent=2), encoding="utf-8")
    print("Saved results/bootstrap_ci_research.json", flush=True)
    print("ALL DONE!", flush=True)


if __name__ == "__main__":
    main()
