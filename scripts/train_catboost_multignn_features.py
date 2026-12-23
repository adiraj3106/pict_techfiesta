"""Multi-GNN-inspired (GFP-style) strictly past-only features for CatBoost M1.

Adds 4 vectorized/timestamp-batched feature families (all strictly ts < t):
  1. USD Currency Normalization (median FX rates learned on TRAIN split only)
  2. Port Numbering & Pair History (new counterparty flags, port index, repeat pair count/recency/amount ratio)
  3. Reciprocal Return-Flow / 2-Cycle (to -> from history, recency, amount conservation)
  4. Edge-Update Pass-Through Matching (exact last-in/last-out amount ratio, log-diff, format match, time gap)
Plus existing vectorized ratios/bursts from src.derived_features.build_derived_features.

Also compares standalone CatBoost (before vs after) and validation-locked logit blend
with the existing XGBoost and Temporal GNN predictions on the exact same split.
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

from src.data import load_dataset_from_config
from src.derived_features import HASHED_G1_CAT_COLS, RAW_CAT_COLS, build_derived_features
from src.evaluate import compute_classification_metrics
from src.features import build_g1_raw_features
from src.models import pick_best_f1_threshold


def _fit_usd_fx_rates_train_only(df: pd.DataFrame) -> dict[str, float]:
    """Estimate USD value per 1 unit of each currency using TRAIN-split cross-currency medians only."""
    tr = df[df["split"] == "train"]
    rates: dict[str, float] = {"US Dollar": 1.0}
    cross = tr[tr["payment_currency"] != tr["receiving_currency"]]
    # Direct pairs with US Dollar
    for cur in pd.unique(pd.concat([tr["payment_currency"], tr["receiving_currency"]])):
        cur = str(cur)
        if cur == "US Dollar":
            continue
        p_to_usd = cross[(cross["payment_currency"] == cur) & (cross["receiving_currency"] == "US Dollar")]
        usd_to_p = cross[(cross["payment_currency"] == "US Dollar") & (cross["receiving_currency"] == cur)]
        estimates = []
        if len(p_to_usd):
            r = (p_to_usd["amount_received"] / np.maximum(p_to_usd["amount_paid"], 1e-9)).to_numpy()
            r = r[np.isfinite(r) & (r > 0)]
            if len(r):
                estimates.append(float(np.median(r)))
        if len(usd_to_p):
            r = (usd_to_p["amount_paid"] / np.maximum(usd_to_p["amount_received"], 1e-9)).to_numpy()
            r = r[np.isfinite(r) & (r > 0)]
            if len(r):
                estimates.append(float(np.median(r)))
        if estimates:
            rates[cur] = float(np.median(estimates))
    return rates


def _build_multignn_past_only_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly past-only (ts < t) Multi-GNN-inspired edge features in timestamp blocks."""
    t0 = time.perf_counter()
    n = len(df)
    print(f"Building Multi-GNN-inspired features for {n:,} rows (strictly ts < t)...", flush=True)

    # 1. USD currency normalization (TRAIN-only FX rates)
    fx = _fit_usd_fx_rates_train_only(df)
    print(f"  Learned {len(fx)} USD FX rates from train split.", flush=True)
    pay_cur = df["payment_currency"].astype(str)
    rec_cur = df["receiving_currency"].astype(str)
    pay_rate = pay_cur.map(fx).fillna(1.0).to_numpy(dtype=np.float64)
    rec_rate = rec_cur.map(fx).fillna(1.0).to_numpy(dtype=np.float64)
    amt_paid = df["amount_paid"].to_numpy(dtype=np.float64)
    amt_recv = df["amount_received"].to_numpy(dtype=np.float64)
    amt_paid_usd = np.maximum(amt_paid * pay_rate, 0.0)
    amt_recv_usd = np.maximum(amt_recv * rec_rate, 0.0)

    # Integer-factorize accounts & formats for fast dict/array lookups
    from_acc_raw = (df["from_bank"].astype(str) + "|" + df["from_account"].astype(str))
    to_acc_raw = (df["to_bank"].astype(str) + "|" + df["to_account"].astype(str))
    all_acc = pd.concat([from_acc_raw, to_acc_raw], ignore_index=True)
    _, acc_uniques = pd.factorize(all_acc, sort=False)
    n_nodes = len(acc_uniques)
    acc_map = pd.Series(np.arange(n_nodes, dtype=np.int32), index=acc_uniques)
    u_arr = from_acc_raw.map(acc_map).to_numpy(dtype=np.int32)
    v_arr = to_acc_raw.map(acc_map).to_numpy(dtype=np.int32)
    fmt_codes, _ = pd.factorize(df["payment_format"].astype(str), sort=False)
    fmt_arr = fmt_codes.astype(np.int16)
    ts_sec = (df["timestamp"].astype("int64") // 10**9).to_numpy(dtype=np.int64)

    # Encode directed edge pair (u, v) into a single int64 key
    base = np.int64(n_nodes + 1)
    uv_arr = u_arr.astype(np.int64) * base + v_arr.astype(np.int64)
    vu_arr = v_arr.astype(np.int64) * base + u_arr.astype(np.int64)

    # Pre-allocate output arrays (float32 / int8)
    s_is_new_peer = np.zeros(n, dtype=np.int8)
    r_is_new_peer = np.zeros(n, dtype=np.int8)
    s_port_idx = np.zeros(n, dtype=np.float32)
    r_port_idx = np.zeros(n, dtype=np.float32)
    pair_past_cnt = np.zeros(n, dtype=np.float32)
    pair_sec_since_last = np.full(n, -1.0, dtype=np.float32)
    pair_amt_ratio_last = np.zeros(n, dtype=np.float32)

    rev_past_cnt = np.zeros(n, dtype=np.float32)
    rev_sec_since_last = np.full(n, -1.0, dtype=np.float32)
    rev_amt_ratio_last = np.zeros(n, dtype=np.float32)

    # Sender pass-through & velocity
    s_sec_last_in = np.full(n, -1.0, dtype=np.float32)
    s_amt_ratio_last_in = np.zeros(n, dtype=np.float32)
    s_logdiff_last_in = np.full(n, -1.0, dtype=np.float32)
    s_same_fmt_last_in = np.zeros(n, dtype=np.int8)
    s_back_to_prev_sender = np.zeros(n, dtype=np.int8)
    s_sec_last_out = np.full(n, -1.0, dtype=np.float32)
    s_logdiff_last_out = np.full(n, -1.0, dtype=np.float32)
    s_same_fmt_last_out = np.zeros(n, dtype=np.int8)
    s_same_amt_last_out = np.zeros(n, dtype=np.int8)

    # Receiver pass-through & velocity
    r_sec_last_in = np.full(n, -1.0, dtype=np.float32)
    r_logdiff_last_in = np.full(n, -1.0, dtype=np.float32)
    r_same_fmt_last_in = np.zeros(n, dtype=np.int8)
    r_sec_last_out = np.full(n, -1.0, dtype=np.float32)
    r_amt_ratio_last_out = np.zeros(n, dtype=np.float32)
    r_logdiff_last_out = np.full(n, -1.0, dtype=np.float32)
    r_same_fmt_last_out = np.zeros(n, dtype=np.int8)

    # Stateful arrays indexed by node id (fast O(1) C-speed NumPy reads/writes)
    last_in_ts = np.full(n_nodes, -1, dtype=np.int64)
    last_in_amt = np.zeros(n_nodes, dtype=np.float64)
    last_in_fmt = np.full(n_nodes, -1, dtype=np.int16)
    last_in_src = np.full(n_nodes, -1, dtype=np.int32)

    last_out_ts = np.full(n_nodes, -1, dtype=np.int64)
    last_out_amt = np.zeros(n_nodes, dtype=np.float64)
    last_out_fmt = np.full(n_nodes, -1, dtype=np.int16)

    # Unique outgoing/incoming peer counts (port index)
    out_port_cnt = np.zeros(n_nodes, dtype=np.int32)
    in_port_cnt = np.zeros(n_nodes, dtype=np.int32)

    # Directed pair dictionaries: key -> (count, last_ts, last_amt_usd)
    pair_cnt: dict[int, int] = {}
    pair_ts: dict[int, int] = {}
    pair_amt: dict[int, float] = {}

    # Find timestamp block boundaries (df is already sorted chronologically!)
    boundaries = np.flatnonzero(ts_sec[1:] != ts_sec[:-1]) + 1
    starts = np.concatenate(([0], boundaries))
    ends = np.concatenate((boundaries, [n]))

    log_paid_usd = np.log1p(amt_paid_usd)
    log_recv_usd = np.log1p(amt_recv_usd)

    for b_idx in range(len(starts)):
        s, e = int(starts[b_idx]), int(ends[b_idx])
        cur_t = int(ts_sec[s])

        # ---- Phase 1: READ strictly past state (ts < cur_t) ----
        for i in range(s, e):
            u = int(u_arr[i])
            v = int(v_arr[i])
            f = int(fmt_arr[i])
            ap = float(amt_paid_usd[i])
            ar = float(amt_recv_usd[i])
            lp = float(log_paid_usd[i])
            lr = float(log_recv_usd[i])
            uv = int(uv_arr[i])
            vu = int(vu_arr[i])

            # Pair & port history
            pc = pair_cnt.get(uv, 0)
            if pc == 0:
                s_is_new_peer[i] = 1
                r_is_new_peer[i] = 1
                s_port_idx[i] = float(out_port_cnt[u])
                r_port_idx[i] = float(in_port_cnt[v])
            else:
                pair_past_cnt[i] = float(pc)
                pair_sec_since_last[i] = float(cur_t - pair_ts[uv])
                prev_a = pair_amt[uv]
                pair_amt_ratio_last[i] = float(ap / (prev_a + 1e-6))
                s_port_idx[i] = float(out_port_cnt[u])
                r_port_idx[i] = float(in_port_cnt[v])

            # Reciprocal return-flow (v -> u)
            rc = pair_cnt.get(vu, 0)
            if rc > 0:
                rev_past_cnt[i] = float(rc)
                rev_sec_since_last[i] = float(cur_t - pair_ts[vu])
                prev_ra = pair_amt[vu]
                rev_amt_ratio_last[i] = float(ap / (prev_ra + 1e-6))

            # Sender last_in (pass-through!)
            lit = last_in_ts[u]
            if lit >= 0:
                s_sec_last_in[i] = float(cur_t - lit)
                lia = last_in_amt[u]
                s_amt_ratio_last_in[i] = float(ap / (lia + 1e-6))
                s_logdiff_last_in[i] = float(abs(lp - np.log1p(lia)))
                if last_in_fmt[u] == f:
                    s_same_fmt_last_in[i] = 1
                if last_in_src[u] == v:
                    s_back_to_prev_sender[i] = 1

            # Sender last_out (velocity / structuring!)
            lot = last_out_ts[u]
            if lot >= 0:
                s_sec_last_out[i] = float(cur_t - lot)
                loa = last_out_amt[u]
                s_logdiff_last_out[i] = float(abs(lp - np.log1p(loa)))
                if last_out_fmt[u] == f:
                    s_same_fmt_last_out[i] = 1
                if abs(ap - loa) <= max(1e-2, 0.001 * max(ap, loa)):
                    s_same_amt_last_out[i] = 1

            # Receiver last_in
            rlit = last_in_ts[v]
            if rlit >= 0:
                r_sec_last_in[i] = float(cur_t - rlit)
                rlia = last_in_amt[v]
                r_logdiff_last_in[i] = float(abs(lr - np.log1p(rlia)))
                if last_in_fmt[v] == f:
                    r_same_fmt_last_in[i] = 1

            # Receiver last_out
            rlot = last_out_ts[v]
            if rlot >= 0:
                r_sec_last_out[i] = float(cur_t - rlot)
                rloa = last_out_amt[v]
                r_amt_ratio_last_out[i] = float(ar / (rloa + 1e-6))
                r_logdiff_last_out[i] = float(abs(lr - np.log1p(rloa)))
                if last_out_fmt[v] == f:
                    r_same_fmt_last_out[i] = 1

        # ---- Phase 2: UPDATE state after entire timestamp block ----
        for i in range(s, e):
            u = int(u_arr[i])
            v = int(v_arr[i])
            f = int(fmt_arr[i])
            ap = float(amt_paid_usd[i])
            ar = float(amt_recv_usd[i])
            uv = int(uv_arr[i])

            pc = pair_cnt.get(uv, 0)
            if pc == 0:
                out_port_cnt[u] += 1
                in_port_cnt[v] += 1
                pair_cnt[uv] = 1
            else:
                pair_cnt[uv] = pc + 1
            pair_ts[uv] = cur_t
            pair_amt[uv] = ap

            last_out_ts[u] = cur_t
            last_out_amt[u] = ap
            last_out_fmt[u] = f

            last_in_ts[v] = cur_t
            last_in_amt[v] = ar
            last_in_fmt[v] = f
            last_in_src[v] = u

    print(f"  Built 29 Multi-GNN-inspired features in {time.perf_counter() - t0:.1f}s", flush=True)

    return pd.DataFrame(
        {
            "mgnn_log_amt_paid_usd": log_paid_usd.astype(np.float32),
            "mgnn_log_amt_recv_usd": log_recv_usd.astype(np.float32),
            "mgnn_usd_spread_ratio": ((amt_paid_usd - amt_recv_usd) / (amt_paid_usd + 1e-6)).astype(np.float32),
            "mgnn_s_is_new_peer": s_is_new_peer,
            "mgnn_r_is_new_peer": r_is_new_peer,
            "mgnn_s_port_idx": np.log1p(s_port_idx).astype(np.float32),
            "mgnn_r_port_idx": np.log1p(r_port_idx).astype(np.float32),
            "mgnn_pair_past_cnt": np.log1p(pair_past_cnt).astype(np.float32),
            "mgnn_pair_log_sec_last": np.where(pair_sec_since_last >= 0, np.log1p(pair_sec_since_last), -1.0).astype(np.float32),
            "mgnn_pair_log_amt_ratio": np.log1p(np.clip(pair_amt_ratio_last, 0.0, 1e6)).astype(np.float32),
            "mgnn_rev_past_cnt": np.log1p(rev_past_cnt).astype(np.float32),
            "mgnn_rev_log_sec_last": np.where(rev_sec_since_last >= 0, np.log1p(rev_sec_since_last), -1.0).astype(np.float32),
            "mgnn_rev_log_amt_ratio": np.log1p(np.clip(rev_amt_ratio_last, 0.0, 1e6)).astype(np.float32),
            "mgnn_s_log_sec_last_in": np.where(s_sec_last_in >= 0, np.log1p(s_sec_last_in), -1.0).astype(np.float32),
            "mgnn_s_log_amt_ratio_last_in": np.log1p(np.clip(s_amt_ratio_last_in, 0.0, 1e6)).astype(np.float32),
            "mgnn_s_logdiff_last_in": s_logdiff_last_in,
            "mgnn_s_same_fmt_last_in": s_same_fmt_last_in,
            "mgnn_s_back_to_prev_sender": s_back_to_prev_sender,
            "mgnn_s_log_sec_last_out": np.where(s_sec_last_out >= 0, np.log1p(s_sec_last_out), -1.0).astype(np.float32),
            "mgnn_s_logdiff_last_out": s_logdiff_last_out,
            "mgnn_s_same_fmt_last_out": s_same_fmt_last_out,
            "mgnn_s_same_amt_last_out": s_same_amt_last_out,
            "mgnn_r_log_sec_last_in": np.where(r_sec_last_in >= 0, np.log1p(r_sec_last_in), -1.0).astype(np.float32),
            "mgnn_r_logdiff_last_in": r_logdiff_last_in,
            "mgnn_r_same_fmt_last_in": r_same_fmt_last_in,
            "mgnn_r_log_sec_last_out": np.where(r_sec_last_out >= 0, np.log1p(r_sec_last_out), -1.0).astype(np.float32),
            "mgnn_r_log_amt_ratio_last_out": np.log1p(np.clip(r_amt_ratio_last_out, 0.0, 1e6)).astype(np.float32),
            "mgnn_r_logdiff_last_out": r_logdiff_last_out,
            "mgnn_r_same_fmt_last_out": r_same_fmt_last_out,
        }
    )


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

    # Low-cardinality native categoricals (plus from_bank / to_bank as CatBoost handles high-card CTR natively!)
    raw_cat = pd.DataFrame(
        {
            "cat_payment_format": df["payment_format"].astype(str).to_numpy(),
            "cat_payment_currency": df["payment_currency"].astype(str).to_numpy(),
            "cat_receiving_currency": df["receiving_currency"].astype(str).to_numpy(),
            "cat_from_bank": df["from_bank"].astype(str).to_numpy(),
            "cat_to_bank": df["to_bank"].astype(str).to_numpy(),
        }
    )

    X = pd.concat([base_df.drop(columns=list(HASHED_G1_CAT_COLS)), derived, mgnn_feats, raw_cat], axis=1)
    cat_cols = list(raw_cat.columns)
    print(f"Total feature count: {X.shape[1]} (categorical: {cat_cols})", flush=True)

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

    # Run CatBoost with Multi-GNN-inspired features (seed=42 first; compare vs baseline CatBoost M1)
    seed = 42
    t0 = time.perf_counter()
    print(f"[CatBoost+MultiGNN seed={seed}] Fitting on {int(tr.sum()):,} rows (depth=8, lr=0.05, sqrt_w={sqrt_w:.2f})...", flush=True)
    model = CatBoostClassifier(
        iterations=1200,
        depth=8,
        learning_rate=0.05,
        l2_leaf_reg=5.0,
        loss_function="Logloss",
        eval_metric="PRAUC",
        class_weights=[1.0, sqrt_w],
        random_seed=seed,
        thread_count=12,
        cat_features=cat_cols,
        od_type="Iter",
        od_wait=80,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(
        X.loc[tr],
        y_train,
        eval_set=(X.loc[va], y_val),
        early_stopping_rounds=80,
        verbose=200,
    )
    pv = model.predict_proba(X.loc[va])[:, 1]
    pt = model.predict_proba(X.loc[te])[:, 1]
    elapsed = round(time.perf_counter() - t0, 1)
    best_iter = int(model.best_iteration_ or 1200)

    th, val_f1 = pick_best_f1_threshold(y_val, pv)
    val_pr = float(average_precision_score(y_val, pv))
    tm = compute_classification_metrics(y_test, pt, th)

    pred_path = pred_dir / f"catboost_mgnn_seed_{seed}.csv"
    pd.concat(
        [
            pd.DataFrame({"tx_id": val_ids, "split": "val", "score": pv}),
            pd.DataFrame({"tx_id": test_ids, "split": "test", "score": pt}),
        ],
        ignore_index=True,
    ).to_csv(pred_path, index=False)

    # Top 20 most important features
    imps = model.get_feature_importance()
    top_feats = sorted(zip(X.columns.tolist(), imps.tolist()), key=lambda z: -z[1])[:20]

    print(
        f"\n[CatBoost+MultiGNN seed={seed}] DONE in {elapsed}s (best_iter={best_iter})\n"
        f"  VAL  PR-AUC: {val_pr:.4f} (vs old CatBoost M1 seed 42: 0.3666)\n"
        f"  TEST PR-AUC: {tm['pr_auc']:.4f} (vs old CatBoost M1 seed 42: 0.3783)\n"
        f"  TEST ROC-AUC: {tm['roc_auc']:.4f} | F1: {tm['f1']:.4f} | R@1%: {tm['recall_at_1_0pct']:.4f}",
        flush=True,
    )
    print("\nTop 20 features:")
    for fname, imp in top_feats:
        print(f"  {fname:36s}: {imp:.2f}")

    # Check validation-locked logit blend with existing Temporal GNN + XGBoost (seed 42)
    gnn_p = ROOT / "results" / f"temporal_gnn_seed_{seed}" / "temporal_gnn_predictions.csv"
    xgb_p = pred_dir / f"xgboost_m1_full_seed_{seed}.csv"
    if gnn_p.exists() and xgb_p.exists():
        gnn_df = pd.read_csv(gnn_p).set_index("tx_id")
        xgb_df = pd.read_csv(xgb_p).set_index("tx_id")
        gv, gt = gnn_df.loc[val_ids, "temporal_gnn_score"].to_numpy(np.float64), gnn_df.loc[test_ids, "temporal_gnn_score"].to_numpy(np.float64)
        xv, xt = xgb_df.loc[val_ids, "score"].to_numpy(np.float64), xgb_df.loc[test_ids, "score"].to_numpy(np.float64)
        eps = 1e-6
        lv = [logit(np.clip(a, eps, 1 - eps)) for a in (xv, pv, gv)]
        lt = [logit(np.clip(a, eps, 1 - eps)) for a in (xt, pt, gt)]
        best_pr, best_w, best_bv = -1.0, None, None
        for i in range(11):
            for j in range(11 - i):
                k = 10 - i - j
                wi, wj, wk = i / 10, j / 10, k / 10
                bv = expit(wi * lv[0] + wj * lv[1] + wk * lv[2])
                pr = float(average_precision_score(y_val, bv))
                if pr > best_pr:
                    best_pr, best_w, best_bv = pr, (wi, wj, wk), bv
        bth, bvf1 = pick_best_f1_threshold(y_val, best_bv)
        bt = expit(best_w[0] * lt[0] + best_w[1] * lt[1] + best_w[2] * lt[2])
        btm = compute_classification_metrics(y_test, bt, bth)
        print(
            f"\n[Logit Blend (XGB + CatBoost+MultiGNN + TempGNN) seed={seed}]\n"
            f"  w={best_w} | VAL PR-AUC: {best_pr:.4f} | TEST PR-AUC: {btm['pr_auc']:.4f} | "
            f"F1: {btm['f1']:.4f} | ROC: {btm['roc_auc']:.4f} | R@1%: {btm['recall_at_1_0pct']:.4f}",
            flush=True,
        )
    else:
        btm = None
        best_w = None
        best_pr = None

    summary = {
        "seed": seed,
        "feature_count": int(X.shape[1]),
        "categorical_columns": cat_cols,
        "best_iteration": best_iter,
        "fit_seconds": elapsed,
        "val_pr_auc": val_pr,
        "val_f1": float(val_f1),
        "threshold": float(th),
        "test_metrics": tm,
        "top_20_features": [{"feature": f, "importance": float(imp)} for f, imp in top_feats],
        "logit_blend_with_gnn": {
            "weights_xgb_cb_gnn": best_w,
            "val_pr_auc": best_pr,
            "test_metrics": btm,
        } if btm is not None else None,
    }
    out_json = out_dir / "catboost_mgnn_features_seed42.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved {out_json}", flush=True)


if __name__ == "__main__":
    main()
