"""Fast exact stratified paired bootstrap (B=1000) for CatBoost+MultiGNN (1500 iters) vs baselines."""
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

from scripts.fast_bootstrap_ci import _find_gnn_predictions, _load_test_scores, _precompute_sorted, _weighted_metrics_from_sorted
from src.data import load_dataset_from_config

SEEDS = (42, 123, 2024)


def _run_bootstrap_custom(
    y: np.ndarray,
    scores_by_name: dict[str, np.ndarray],
    thresholds: dict[str, float],
    deltas: list[tuple[str, str]],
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

    ms = {name: {m: [] for m in ("pr_auc", "roc_auc", "f1", "recall_at_1_0pct")} for name in names}
    ds = {f"{a}_minus_{b}": {m: [] for m in ("pr_auc", "roc_auc", "f1", "recall_at_1_0pct")} for a, b in deltas}

    for _ in range(n_boot):
        w = np.zeros(n, dtype=np.float64)
        w[pos_idx] = np.bincount(rng.integers(0, n_pos, size=n_pos), minlength=n_pos)
        w[neg_idx] = np.bincount(rng.integers(0, n_neg, size=n_neg), minlength=n_neg)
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

    pred_dir = ROOT / "work" / "model_predictions"
    mgnn = json.loads((ROOT / "results" / "catboost_mgnn_gpu1500_summary.json").read_text(encoding="utf-8"))
    old_cb = json.loads((ROOT / "results" / "catboost_m1_summary.json").read_text(encoding="utf-8"))
    hybrid = json.loads((ROOT / "results" / "hybrid_blend_comparison.json").read_text(encoding="utf-8"))

    mgnn_by_seed = {r["seed"]: r for r in mgnn["standalone_by_seed"]}
    mgnn_blend_by_seed = {r["seed"]: r for r in mgnn["blend_by_seed"]}
    old_cb_by_seed = {r["seed"]: r for r in old_cb["by_seed"]}
    xgb_by_seed = {r["seed"]: r for r in hybrid["standalone_by_seed"]["xgboost_full"]}

    eps = 1e-6
    scores = {k: [] for k in ("xgb_full", "old_catboost_m1", "cb_mgnn_1500", "blend_mgnn_logit")}
    ths = {k: [] for k in scores}

    for seed in SEEDS:
        xs = _load_test_scores(pred_dir / f"xgboost_m1_full_seed_{seed}.csv", "score", test_ids)
        ocs = _load_test_scores(pred_dir / f"catboost_m1_seed_{seed}.csv", "score", test_ids)
        cs = _load_test_scores(pred_dir / f"catboost_mgnn_gpu1500_seed_{seed}.csv", "score", test_ids)
        gs = _load_test_scores(_find_gnn_predictions(seed), "temporal_gnn_score", test_ids)
        wx, wc, wg = mgnn_blend_by_seed[seed]["weights_xgb_cb_gnn"]
        bs = expit(
            wx * logit(np.clip(xs, eps, 1 - eps))
            + wc * logit(np.clip(cs, eps, 1 - eps))
            + wg * logit(np.clip(gs, eps, 1 - eps))
        )
        scores["xgb_full"].append(xs)
        scores["old_catboost_m1"].append(ocs)
        scores["cb_mgnn_1500"].append(cs)
        scores["blend_mgnn_logit"].append(bs)
        ths["xgb_full"].append(float(xgb_by_seed[seed]["threshold"]))
        ths["old_catboost_m1"].append(float(old_cb_by_seed[seed]["threshold"]))
        ths["cb_mgnn_1500"].append(float(mgnn_by_seed[seed]["threshold"]))
        ths["blend_mgnn_logit"].append(float(mgnn_blend_by_seed[seed]["threshold"]))

    avg_scores = {k: np.mean(v, axis=0) for k, v in scores.items()}
    avg_ths = {k: float(np.mean(v)) for k, v in ths.items()}

    deltas = [
        ("cb_mgnn_1500", "old_catboost_m1"),
        ("cb_mgnn_1500", "xgb_full"),
        ("blend_mgnn_logit", "old_catboost_m1"),
        ("blend_mgnn_logit", "cb_mgnn_1500"),
    ]
    print("Running stratified paired bootstrap (B=1000) on 3-seed averaged scores...", flush=True)
    ci_avg = _run_bootstrap_custom(y_test, avg_scores, avg_ths, deltas, n_boot=1000, seed=42)

    out_path = ROOT / "results" / "bootstrap_ci_mgnn1500.json"
    out_path.write_text(
        json.dumps(
            {
                "note": (
                    "Stratified paired bootstrap (B=1000) on the synthetic HI-Small test split "
                    "(641,622 transactions, 826 positive labels). Compares strictly past-only "
                    "CatBoost+MultiGNN (1500 iters) and its validation-locked 3-way logit blend "
                    "against prior baselines."
                ),
                "three_seed_averaged_scores": ci_avg,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)
    print("\n--- 3-seed averaged scores (PR-AUC / F1 95% CI) ---")
    for name, m in ci_avg["models"].items():
        p, f, r = m["pr_auc"], m["f1"], m["recall_at_1_0pct"]
        print(f"  {name:18s}: PR-AUC {p['mean']:.4f} [{p['ci95_low']:.4f}, {p['ci95_high']:.4f}] | F1 {f['mean']:.4f} [{f['ci95_low']:.4f}, {f['ci95_high']:.4f}] | R@1% {r['mean']:.4f}")
    print("\n--- Paired PR-AUC deltas (95% CI) ---")
    for name, m in ci_avg["deltas"].items():
        p = m["pr_auc"]
        f = m["f1"]
        print(f"  {name:34s}: PR-AUC {p['mean']:+.4f} [{p['ci95_low']:+.4f}, {p['ci95_high']:+.4f}] | F1 {f['mean']:+.4f} [{f['ci95_low']:+.4f}, {f['ci95_high']:+.4f}]")


if __name__ == "__main__":
    main()
