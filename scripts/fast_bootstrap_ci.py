"""Fast exact stratified paired bootstrap (B=1000) for finalized FT-04 models and logit blend.

Pre-sorts each model's held-out test scores once and computes exact bootstrap PR-AUC, ROC-AUC,
F1, and Recall@1% using integer sample-multiplicity weights via vectorized NumPy cumsums.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data import load_dataset_from_config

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


def _load_test_scores(path: Path, col: str, test_ids: np.ndarray) -> np.ndarray:
    frame = pd.read_csv(path).set_index("tx_id")
    return frame.loc[test_ids, col].to_numpy(dtype=np.float64)


def _precompute_sorted(y: np.ndarray, scores: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    order = np.argsort(-scores, kind="mergesort")
    return order, y[order].astype(np.int64), scores[order]


def _weighted_metrics_from_sorted(
    order: np.ndarray,
    y_sorted: np.ndarray,
    scores_sorted: np.ndarray,
    threshold: float,
    weights: np.ndarray,
    total_pos: float,
    total_neg: float,
    k_1pct: int,
) -> dict[str, float]:
    w = weights[order]
    tp = np.cumsum(w * y_sorted)
    pred_pos = np.cumsum(w)
    fp = pred_pos - tp

    # PR-AUC (average precision, matching sklearn)
    pos_mask = (w > 0) & (y_sorted == 1)
    prec = tp[pos_mask] / np.maximum(1.0, pred_pos[pos_mask])
    pr_auc = float(np.sum(prec * w[pos_mask]) / max(1.0, total_pos))

    # ROC-AUC (trapezoidal on unique score steps or exact step sum)
    tpr = tp / max(1.0, total_pos)
    fpr = fp / max(1.0, total_neg)
    dfpr = np.diff(np.concatenate(([0.0], fpr)))
    roc_auc = float(np.sum(tpr * dfpr))

    # F1 at locked validation threshold
    pred_mask = scores_sorted >= threshold
    tp_th = float(np.sum(w[pred_mask] * y_sorted[pred_mask]))
    fp_th = float(np.sum(w[pred_mask] * (1 - y_sorted[pred_mask])))
    fn_th = total_pos - tp_th
    denom = 2.0 * tp_th + fp_th + fn_th
    f1 = (2.0 * tp_th / denom) if denom > 0 else 0.0

    # Recall@Top 1%
    idx_k = int(np.searchsorted(pred_pos, k_1pct, side="left"))
    idx_k = min(idx_k, len(tp) - 1)
    recall_1pct = float(tp[idx_k] / max(1.0, total_pos))

    return {
        "pr_auc": pr_auc,
        "roc_auc": roc_auc,
        "f1": f1,
        "recall_at_1_0pct": recall_1pct,
    }


def _run_bootstrap(
    y: np.ndarray,
    scores_by_name: dict[str, np.ndarray],
    thresholds: dict[str, float],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, object]:
    rng = np.random.default_rng(seed)
    n = len(y)
    pos_idx = np.flatnonzero(y == 1)
    neg_idx = np.flatnonzero(y == 0)
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    k_1pct = max(1, int(round(n * 0.01)))

    sorted_data = {name: _precompute_sorted(y, s) for name, s in scores_by_name.items()}
    names = list(scores_by_name.keys())
    deltas = [
        ("catboost", "xgboost"),
        ("catboost", "temporal_gnn"),
        ("blend_logit", "catboost"),
        ("blend_logit", "xgboost"),
    ]
    deltas = [(a, b) for a, b in deltas if a in scores_by_name and b in scores_by_name]

    ms = {name: {m: [] for m in ("pr_auc", "roc_auc", "f1", "recall_at_1_0pct")} for name in names}
    ds = {f"{a}_minus_{b}": {m: [] for m in ("pr_auc", "roc_auc", "f1", "recall_at_1_0pct")} for a, b in deltas}

    for i in range(n_boot):
        w = np.zeros(n, dtype=np.float64)
        wp = np.bincount(rng.integers(0, n_pos, size=n_pos), minlength=n_pos)
        wn = np.bincount(rng.integers(0, n_neg, size=n_neg), minlength=n_neg)
        w[pos_idx] = wp
        w[neg_idx] = wn
        cur = {}
        for name in names:
            order, y_s, s_s = sorted_data[name]
            m = _weighted_metrics_from_sorted(order, y_s, s_s, thresholds[name], w, float(n_pos), float(n_neg), k_1pct)
            cur[name] = m
            for k, v in m.items():
                ms[name][k].append(v)
        for a, b in deltas:
            key = f"{a}_minus_{b}"
            for k in ("pr_auc", "roc_auc", "f1", "recall_at_1_0pct"):
                ds[key][k].append(cur[a][k] - cur[b][k])

    def summ(vals: list[float]) -> dict[str, float]:
        a = np.asarray(vals, dtype=np.float64)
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
        "models": {n: {k: summ(v) for k, v in d.items()} for n, d in ms.items()},
        "deltas": {n: {k: summ(v) for k, v in d.items()} for n, d in ds.items()},
    }


def main() -> None:
    t0 = time.perf_counter()
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text(encoding="utf-8"))
    df, _ = load_dataset_from_config(cfg, mode="sample")
    te = df["split"].to_numpy() == "test"
    test_ids = df.loc[te, "tx_id"].to_numpy()
    y_test = df.loc[te, "label"].to_numpy(dtype=np.int8)

    hybrid = json.loads((ROOT / "results" / "hybrid_blend_comparison.json").read_text(encoding="utf-8"))
    logit_by_seed = {r["seed"]: r for r in hybrid["blends_by_seed"]["logit"]}
    xgb_by_seed = {r["seed"]: r for r in hybrid["standalone_by_seed"]["xgboost_full"]}
    cb_by_seed = {r["seed"]: r for r in hybrid["standalone_by_seed"]["catboost_m1_raw_cats"]}
    gnn_by_seed = {r["seed"]: r for r in hybrid["standalone_by_seed"]["temporal_gnn_g2_g5"]}

    eps = 1e-6
    per_seed_scores = {k: [] for k in ("xgboost", "catboost", "temporal_gnn", "blend_logit")}
    per_seed_th = {k: [] for k in ("xgboost", "catboost", "temporal_gnn", "blend_logit")}

    for seed in SEEDS:
        xs = _load_test_scores(ROOT / "work" / "model_predictions" / f"xgboost_m1_full_seed_{seed}.csv", "score", test_ids)
        cs = _load_test_scores(ROOT / "work" / "model_predictions" / f"catboost_m1_seed_{seed}.csv", "score", test_ids)
        gs = _load_test_scores(_find_gnn_predictions(seed), "temporal_gnn_score", test_ids)
        w = logit_by_seed[seed]["weights"]
        bs = expit(
            w["xgboost"] * logit(np.clip(xs, eps, 1 - eps))
            + w["catboost"] * logit(np.clip(cs, eps, 1 - eps))
            + w["temporal_gnn"] * logit(np.clip(gs, eps, 1 - eps))
        )
        per_seed_scores["xgboost"].append(xs)
        per_seed_scores["catboost"].append(cs)
        per_seed_scores["temporal_gnn"].append(gs)
        per_seed_scores["blend_logit"].append(bs)
        per_seed_th["xgboost"].append(float(xgb_by_seed[seed]["threshold"]))
        per_seed_th["catboost"].append(float(cb_by_seed[seed]["threshold"]))
        per_seed_th["temporal_gnn"].append(float(gnn_by_seed[seed]["threshold"]))
        per_seed_th["blend_logit"].append(float(logit_by_seed[seed]["validation"]["threshold"]))

    avg_scores = {k: np.mean(v, axis=0) for k, v in per_seed_scores.items()}
    avg_th = {k: float(np.mean(v)) for k, v in per_seed_th.items()}
    s42_scores = {k: v[0] for k, v in per_seed_scores.items()}
    s42_th = {k: v[0] for k, v in per_seed_th.items()}

    print("Running fast vectorized stratified paired bootstrap (B=1000)...", flush=True)
    ci_avg = _run_bootstrap(y_test, avg_scores, avg_th, n_boot=1000, seed=42)
    ci_s42 = _run_bootstrap(y_test, s42_scores, s42_th, n_boot=1000, seed=42)

    out_path = ROOT / "results" / "bootstrap_ci_research.json"
    out_path.write_text(
        json.dumps(
            {
                "note": (
                    "Stratified paired bootstrap (B=1000) on the synthetic HI-Small test split "
                    "(641,622 transactions, 826 positive labels). Intervals reflect test-set sampling "
                    "uncertainty only, not real-world AML performance."
                ),
                "best_blend_mode": "logit",
                "three_seed_averaged_scores": ci_avg,
                "seed_42_scores": ci_s42,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)
    print("\n--- 3-seed averaged scores (PR-AUC 95% CI) ---")
    for name, m in ci_avg["models"].items():
        p = m["pr_auc"]
        f = m["f1"]
        r = m["recall_at_1_0pct"]
        print(f"  {name:14s}: PR-AUC {p['mean']:.4f} [{p['ci95_low']:.4f}, {p['ci95_high']:.4f}] | F1 {f['mean']:.4f} [{f['ci95_low']:.4f}, {f['ci95_high']:.4f}] | R@1% {r['mean']:.4f}")
    print("\n--- Key paired deltas (PR-AUC 95% CI) ---")
    for name, m in ci_avg["deltas"].items():
        p = m["pr_auc"]
        print(f"  {name:24s}: {p['mean']:+.4f} [{p['ci95_low']:+.4f}, {p['ci95_high']:+.4f}]")


if __name__ == "__main__":
    main()
