"""Controlled, validation-first research experiments for FT-04 AML detection.

Tests three targeted, leakage-safe improvements over the current baseline:
  1. XGBoost M1 full-training: native categoricals (replacing CRC32 hashes),
     gentler class weighting (raw ratio vs sqrt vs 1.0), and derived G2 ratio/burst features.
  2. CatBoost M1 full-training: clean multi-seed baseline + derived features variant.
  3. Upgraded ensembling: raw probability vs log-odds vs rank-average blending
     (weights and thresholds selected strictly on validation) with paired bootstrap 95% CIs.

Run from the ft04 project root:
    .\\.venv\\Scripts\\python.exe .\\run_research_experiments.py
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
import yaml
from catboost import CatBoostClassifier
from scipy.stats import rankdata
from sklearn.metrics import average_precision_score

from src.derived_features import HASHED_G1_CAT_COLS, RAW_CAT_COLS, build_derived_features
from src.evaluate import aggregate_seed_metrics, compute_classification_metrics, recall_at_top_k
from src.models import apply_weighted_score_blend, pick_best_f1_threshold, select_weighted_score_blend


def _safe_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    clipped = np.clip(np.asarray(p, dtype=np.float64), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def _percentile_rank(scores: np.ndarray) -> np.ndarray:
    s = np.asarray(scores, dtype=np.float64)
    return rankdata(s, method="average") / max(1, len(s))


def _load_gnn_scores(seed: int, val_ids: np.ndarray, test_ids: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str] | None:
    out = Path("results")
    candidates = [
        out / f"temporal_gnn_seed_{seed}" / "temporal_gnn_predictions.csv",
        Path("work/gnn_trials") / f"selected_g2_g5_seed_{seed}" / "temporal_gnn_predictions.csv",
    ]
    if seed == 42:
        candidates.append(out / "temporal_gnn_predictions.csv")
    path = next((p for p in candidates if p.exists()), None)
    if path is None:
        return None
    frame = pd.read_csv(path)
    if "tx_id" not in frame or "temporal_gnn_score" not in frame:
        return None
    if frame["tx_id"].duplicated().any():
        return None
    indexed = frame.set_index("tx_id")
    if len(pd.Index(val_ids).difference(indexed.index)) or len(pd.Index(test_ids).difference(indexed.index)):
        return None
    return (
        indexed.loc[val_ids, "temporal_gnn_score"].to_numpy(dtype=np.float64),
        indexed.loc[test_ids, "temporal_gnn_score"].to_numpy(dtype=np.float64),
        str(path),
    )


def _save_predictions(path: Path, val_ids: np.ndarray, val_scores: np.ndarray, test_ids: np.ndarray, test_scores: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat(
        [
            pd.DataFrame({"tx_id": val_ids, "split": "val", "score": val_scores}),
            pd.DataFrame({"tx_id": test_ids, "split": "test", "score": test_scores}),
        ],
        ignore_index=True,
    ).to_csv(path, index=False)


def _paired_bootstrap_delta(
    y_true: np.ndarray,
    scores_a: np.ndarray,
    scores_b: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    """Stratified-safe paired bootstrap 95% CI for (B - A) PR-AUC and Recall@1%."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    pr_deltas = np.empty(n_boot, dtype=np.float64)
    r1_deltas = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        if yt.sum() == 0:
            pr_deltas[i] = 0.0
            r1_deltas[i] = 0.0
            continue
        pr_deltas[i] = average_precision_score(yt, scores_b[idx]) - average_precision_score(yt, scores_a[idx])
        r1_deltas[i] = recall_at_top_k(yt, scores_b[idx], 0.01) - recall_at_top_k(yt, scores_a[idx], 0.01)
    return {
        "pr_auc_delta": {
            "point": float(average_precision_score(y_true, scores_b) - average_precision_score(y_true, scores_a)),
            "ci95_low": float(np.percentile(pr_deltas, 2.5)),
            "ci95_high": float(np.percentile(pr_deltas, 97.5)),
        },
        "recall_at_1pct_delta": {
            "point": float(recall_at_top_k(y_true, scores_b, 0.01) - recall_at_top_k(y_true, scores_a, 0.01)),
            "ci95_low": float(np.percentile(r1_deltas, 2.5)),
            "ci95_high": float(np.percentile(r1_deltas, 97.5)),
        },
    }


def _fit_xgb_variant(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    scale_pos_weight: float,
    enable_categorical: bool,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, int]:
    model = xgb.XGBClassifier(
        n_estimators=600,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=5,
        reg_lambda=2.0,
        scale_pos_weight=scale_pos_weight,
        objective="binary:logistic",
        eval_metric="aucpr",
        tree_method="hist",
        enable_categorical=enable_categorical,
        random_state=seed,
        n_jobs=4,
        early_stopping_rounds=40,
    )
    model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    val_scores = model.predict_proba(X_val)[:, 1]
    test_scores = model.predict_proba(X_test)[:, 1]
    val_ap = float(average_precision_score(y_val, val_scores))
    thresh, val_f1 = pick_best_f1_threshold(y_val, val_scores)
    best_iter = int(getattr(model, "best_iteration", 599))
    return val_scores, test_scores, val_ap, float(val_f1), float(thresh), best_iter


def _fit_catboost_variant(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    cat_cols: List[str],
    positive_weight: float,
    seed: int,
    cfg_cb: Dict,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, int]:
    model = CatBoostClassifier(
        iterations=int(cfg_cb.get("iterations", 800)),
        depth=int(cfg_cb.get("depth", 8)),
        learning_rate=float(cfg_cb.get("learning_rate", 0.04)),
        loss_function="Logloss",
        eval_metric="PRAUC:type=Classic;use_weights=False",
        class_weights=[1.0, positive_weight],
        random_seed=seed,
        thread_count=int(cfg_cb.get("thread_count", 4)),
        cat_features=cat_cols,
        od_type="Iter",
        od_wait=int(cfg_cb.get("early_stopping_rounds", 60)),
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=(X_val, y_val),
        early_stopping_rounds=int(cfg_cb.get("early_stopping_rounds", 60)),
        verbose=200,
    )
    val_scores = model.predict_proba(X_val)[:, 1]
    test_scores = model.predict_proba(X_test)[:, 1]
    val_ap = float(average_precision_score(y_val, val_scores))
    thresh, val_f1 = pick_best_f1_threshold(y_val, val_scores)
    best_iter = int(model.best_iteration_ or cfg_cb.get("iterations", 800))
    return val_scores, test_scores, val_ap, float(val_f1), float(thresh), best_iter


def _evaluate_blend_modes(
    y_val: np.ndarray,
    y_test: np.ndarray,
    val_models: Dict[str, np.ndarray],
    test_models: Dict[str, np.ndarray],
    step: float = 0.1,
) -> Dict[str, Dict]:
    """Compare raw-prob, log-odds, and percentile-rank blends (validation-only selection)."""
    transforms = {
        "raw_prob": lambda s: s,
        "log_odds": _safe_logit,
        "rank_avg": _percentile_rank,
    }
    results: Dict[str, Dict] = {}
    for mode_name, fn in transforms.items():
        v_map = {k: fn(v) for k, v in val_models.items()}
        t_map = {k: fn(v) for k, v in test_models.items()}
        weights, _, thresh, val_meta = select_weighted_score_blend(y_val, v_map, step=step)
        blend_test = apply_weighted_score_blend(t_map, weights)
        results[mode_name] = {
            "weights": weights,
            "val_pr_auc": float(val_meta["val_pr_auc"]),
            "val_f1": float(val_meta["val_f1"]),
            "threshold": float(thresh),
            "test_metrics": compute_classification_metrics(y_test, blend_test, thresh),
            "_test_scores": blend_test,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override config seeds.")
    parser.add_argument("--bootstrap", type=int, default=400, help="Paired bootstrap iterations.")
    parser.add_argument("--skip-catboost", action="store_true", help="Skip CatBoost runs.")
    parser.add_argument("--skip-xgb-ablation", action="store_true", help="Skip XGBoost weighting/cat ablation.")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    out = Path(cfg.get("output_dir", "results"))
    cache_path = Path((out / "feature_cache_path.txt").read_text(encoding="utf-8").strip())
    meta = json.loads((out / "feature_cache_metadata.json").read_text(encoding="utf-8"))
    seeds = args.seeds if args.seeds else [int(s) for s in cfg.get("seeds", [42, 123, 2024])]
    cfg_cb = cfg.get("models", {}).get("catboost", {})

    print(f"Loading feature cache: {cache_path}", flush=True)
    data = pd.read_parquet(cache_path)
    groups = meta["feature_groups"]
    m1_groups = ["G1", "G2", "G3", "G4"] + (["G5"] if groups.get("G5") else [])
    m1_cols = [c for g in m1_groups for c in groups[g]]
    m1_no_hash_cols = [c for c in m1_cols if c not in HASHED_G1_CAT_COLS]

    has_raw_cats = set(RAW_CAT_COLS).issubset(data.columns)
    print(f"Raw categorical columns present: {has_raw_cats}", flush=True)

    print("Building vectorized derived features (strictly past-only)...", flush=True)
    t0 = time.perf_counter()
    derived_df = build_derived_features(data)
    derived_cols = list(derived_df.columns)
    print(f"Built {len(derived_cols)} derived features in {time.perf_counter() - t0:.2f}s", flush=True)

    train_mask = data["split"].to_numpy() == "train"
    val_mask = data["split"].to_numpy() == "val"
    test_mask = data["split"].to_numpy() == "test"

    y_train = data.loc[train_mask, "label"].to_numpy(dtype=np.int8)
    y_val = data.loc[val_mask, "label"].to_numpy(dtype=np.int8)
    y_test = data.loc[test_mask, "label"].to_numpy(dtype=np.int8)
    val_ids = data.loc[val_mask, "tx_id"].to_numpy()
    test_ids = data.loc[test_mask, "tx_id"].to_numpy()

    raw_ratio = float((y_train == 0).sum() / max(1, (y_train == 1).sum()))
    sqrt_ratio = float(np.sqrt(raw_ratio))
    print(f"Train rows={int(train_mask.sum()):,} | raw_ratio={raw_ratio:.2f} | sqrt_ratio={sqrt_ratio:.2f}", flush=True)

    pred_dir = Path("work/model_predictions")
    pred_dir.mkdir(parents=True, exist_ok=True)

    xgb_ablation_records: List[Dict] = []
    xgb_best_by_seed: Dict[int, Dict] = {}
    cb_records: List[Dict] = []
    cb_best_by_seed: Dict[int, Dict] = {}
    blend_summary: Dict[int, Dict] = {}

    # 1. XGBoost ablation on first seed to pick weighting & feature set via validation PR-AUC.
    if not args.skip_xgb_ablation:
        probe_seed = seeds[0]
        print(f"\n=== XGBoost M1 Ablation (seed={probe_seed}, selection by val PR-AUC) ===", flush=True)
        configs = [
            ("xgb_m1_raw_wt_hash", m1_cols, False, raw_ratio, False),
            ("xgb_m1_sqrt_wt_hash", m1_cols, False, sqrt_ratio, False),
            ("xgb_m1_unweighted_hash", m1_cols, False, 1.0, False),
        ]
        if has_raw_cats:
            configs.extend([
                ("xgb_m1_sqrt_wt_natcat", m1_no_hash_cols, True, sqrt_ratio, False),
                ("xgb_m1_unweighted_natcat", m1_no_hash_cols, True, 1.0, False),
                ("xgb_m1_sqrt_wt_natcat_derived", m1_no_hash_cols, True, sqrt_ratio, True),
                ("xgb_m1_unweighted_natcat_derived", m1_no_hash_cols, True, 1.0, True),
            ])
        else:
            configs.append(("xgb_m1_sqrt_wt_hash_derived", m1_cols, False, sqrt_ratio, True))

        best_cfg = None
        best_val_ap = -1.0

        for name, base_cols, use_natcat, spw, use_derived in configs:
            started = time.perf_counter()
            parts = [data[base_cols].astype(np.float32)]
            if use_derived:
                parts.append(derived_df)
            if use_natcat:
                cat_frame = data[list(RAW_CAT_COLS)].astype("category")
                parts.append(cat_frame)
            X_all = pd.concat(parts, axis=1)
            vs, ts, val_ap, val_f1, thresh, best_iter = _fit_xgb_variant(
                X_all.loc[train_mask], y_train, X_all.loc[val_mask], y_val, X_all.loc[test_mask],
                scale_pos_weight=spw, enable_categorical=use_natcat, seed=probe_seed,
            )
            tm = compute_classification_metrics(y_test, ts, thresh)
            rec = {
                "variant": name, "seed": probe_seed, "scale_pos_weight": round(spw, 4),
                "native_cat": use_natcat, "derived": use_derived, "best_iter": best_iter,
                "val_pr_auc": val_ap, "val_f1": val_f1, "seconds": round(time.perf_counter() - started, 2),
                **tm,
            }
            xgb_ablation_records.append(rec)
            print(f"  {name}: val_AP={val_ap:.6f} | test_AP={tm['pr_auc']:.6f} | R@1%={tm['recall_at_1_0pct']:.4f} | {rec['seconds']:.1f}s", flush=True)
            if val_ap > best_val_ap:
                best_val_ap = val_ap
                best_cfg = (name, base_cols, use_natcat, spw, use_derived)
                xgb_best_by_seed[probe_seed] = {"variant": name, "val_scores": vs, "test_scores": ts, "val_pr_auc": val_ap, "metrics": tm}
            del X_all, parts
            gc.collect()

        # Run remaining seeds for the validation-selected XGBoost winner.
        assert best_cfg is not None
        win_name, win_cols, win_natcat, win_spw, win_derived = best_cfg
        print(f"\nSelected XGBoost variant (val PR-AUC): {win_name} (val_AP={best_val_ap:.6f})", flush=True)
        for seed in seeds:
            if seed == probe_seed:
                _save_predictions(
                    pred_dir / f"xgb_research_best_seed_{seed}.csv",
                    val_ids, xgb_best_by_seed[seed]["val_scores"],
                    test_ids, xgb_best_by_seed[seed]["test_scores"],
                )
                continue
            started = time.perf_counter()
            parts = [data[win_cols].astype(np.float32)]
            if win_derived:
                parts.append(derived_df)
            if win_natcat:
                parts.append(data[list(RAW_CAT_COLS)].astype("category"))
            X_all = pd.concat(parts, axis=1)
            vs, ts, val_ap, val_f1, thresh, best_iter = _fit_xgb_variant(
                X_all.loc[train_mask], y_train, X_all.loc[val_mask], y_val, X_all.loc[test_mask],
                scale_pos_weight=win_spw, enable_categorical=win_natcat, seed=seed,
            )
            tm = compute_classification_metrics(y_test, ts, thresh)
            xgb_ablation_records.append({
                "variant": win_name, "seed": seed, "scale_pos_weight": round(win_spw, 4),
                "native_cat": win_natcat, "derived": win_derived, "best_iter": best_iter,
                "val_pr_auc": val_ap, "val_f1": val_f1, "seconds": round(time.perf_counter() - started, 2),
                **tm,
            })
            xgb_best_by_seed[seed] = {"variant": win_name, "val_scores": vs, "test_scores": ts, "val_pr_auc": val_ap, "metrics": tm}
            _save_predictions(pred_dir / f"xgb_research_best_seed_{seed}.csv", val_ids, vs, test_ids, ts)
            print(f"  {win_name} seed={seed}: val_AP={val_ap:.6f} | test_AP={tm['pr_auc']:.6f} | R@1%={tm['recall_at_1_0pct']:.4f}", flush=True)
            del X_all, parts
            gc.collect()

    # 2. CatBoost M1 baseline vs +derived features (requires raw categorical columns).
    if not args.skip_catboost and has_raw_cats:
        print("\n=== CatBoost M1 Multi-Seed Experiments ===", flush=True)
        cat_cols = list(RAW_CAT_COLS)
        cb_variants = [
            ("CatBoost_M1_baseline", False),
            ("CatBoost_M1_derived", True),
        ]
        for v_name, use_derived in cb_variants:
            parts = [data[m1_no_hash_cols].astype(np.float32)]
            if use_derived:
                parts.append(derived_df)
            parts.append(data[cat_cols])
            X_all = pd.concat(parts, axis=1)
            for seed in seeds:
                started = time.perf_counter()
                print(f"  Fitting {v_name} seed={seed} ({X_all.shape[1]} features)...", flush=True)
                vs, ts, val_ap, val_f1, thresh, best_iter = _fit_catboost_variant(
                    X_all.loc[train_mask], y_train, X_all.loc[val_mask], y_val, X_all.loc[test_mask],
                    cat_cols=cat_cols, positive_weight=sqrt_ratio, seed=seed, cfg_cb=cfg_cb,
                )
                tm = compute_classification_metrics(y_test, ts, thresh)
                rec = {
                    "model": v_name, "seed": seed, "features": X_all.shape[1],
                    "val_pr_auc": val_ap, "val_f1": val_f1, "best_iter": best_iter,
                    "seconds": round(time.perf_counter() - started, 2),
                    **tm,
                }
                cb_records.append(rec)
                _save_predictions(pred_dir / f"{v_name.lower()}_seed_{seed}.csv", val_ids, vs, test_ids, ts)
                print(f"  {v_name} seed={seed}: val_AP={val_ap:.6f} | test_AP={tm['pr_auc']:.6f} | R@1%={tm['recall_at_1_0pct']:.4f} | {rec['seconds']:.1f}s", flush=True)
                prev = cb_best_by_seed.get(seed)
                if prev is None or val_ap > prev["val_pr_auc"]:
                    cb_best_by_seed[seed] = {"variant": v_name, "val_scores": vs, "test_scores": ts, "val_pr_auc": val_ap, "metrics": tm}
            del X_all, parts
            gc.collect()
    elif not args.skip_catboost:
        print("\nSkipping CatBoost: cache is missing raw categorical columns (rebuild with prepare_feature_cache.py).", flush=True)

    # 3. Blend evaluation (raw_prob vs log_odds vs rank_avg) with paired bootstrap 95% CIs.
    print("\n=== Ensemble Blending & Paired Bootstrap CIs ===", flush=True)
    for seed in seeds:
        val_models: Dict[str, np.ndarray] = {}
        test_models: Dict[str, np.ndarray] = {}
        if seed in xgb_best_by_seed:
            val_models["xgboost"] = xgb_best_by_seed[seed]["val_scores"]
            test_models["xgboost"] = xgb_best_by_seed[seed]["test_scores"]
        if seed in cb_best_by_seed:
            val_models["catboost"] = cb_best_by_seed[seed]["val_scores"]
            test_models["catboost"] = cb_best_by_seed[seed]["test_scores"]
        gnn_loaded = _load_gnn_scores(seed, val_ids, test_ids)
        if gnn_loaded is not None:
            val_models["temporal_gnn"], test_models["temporal_gnn"], gnn_path = gnn_loaded
        else:
            gnn_path = None
        if len(val_models) < 2:
            print(f"  seed={seed}: fewer than 2 models available; skipping blend.", flush=True)
            continue

        blends = _evaluate_blend_modes(y_val, y_test, val_models, test_models, step=0.1)
        best_single_name = max(val_models, key=lambda n: average_precision_score(y_val, val_models[n]))
        best_blend_name = max(blends, key=lambda n: blends[n]["val_pr_auc"])
        ci = _paired_bootstrap_delta(
            y_test,
            test_models[best_single_name],
            blends[best_blend_name]["_test_scores"],
            n_boot=args.bootstrap,
            seed=seed,
        )
        # Strip internal numpy arrays before JSON dump.
        serializable_blends = {
            k: {mk: mv for mk, mv in v.items() if mk != "_test_scores"}
            for k, v in blends.items()
        }
        blend_summary[seed] = {
            "models": list(val_models),
            "gnn_prediction_file": gnn_path,
            "best_single_by_val": best_single_name,
            "best_blend_by_val": best_blend_name,
            "blends": serializable_blends,
            "bootstrap_vs_best_single": ci,
        }
        bt = serializable_blends[best_blend_name]["test_metrics"]
        print(
            f"  seed={seed}: best_single={best_single_name} | best_blend={best_blend_name} "
            f"| weights={serializable_blends[best_blend_name]['weights']} "
            f"| test_AP={bt['pr_auc']:.6f} | R@1%={bt['recall_at_1_0pct']:.4f} "
            f"| ΔPR-AUC={ci['pr_auc_delta']['point']:+.6f} "
            f"[{ci['pr_auc_delta']['ci95_low']:+.6f}, {ci['pr_auc_delta']['ci95_high']:+.6f}]",
            flush=True,
        )

    summary = {
        "cache_path": str(cache_path),
        "seeds": seeds,
        "has_raw_cats": has_raw_cats,
        "derived_feature_count": len(derived_cols),
        "xgb_ablation": xgb_ablation_records,
        "catboost_by_seed": cb_records,
        "catboost_aggregated": aggregate_seed_metrics(cb_records).to_dict(orient="records") if cb_records else [],
        "blend_evaluation": blend_summary,
    }
    summary_path = out / "research_experiments_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {summary_path}", flush=True)


if __name__ == "__main__":
    main()
