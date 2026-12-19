"""Vectorized, strictly past-only derived features computed from cached G1-G5 columns.

All features here are deterministic row-wise transforms of columns that are already
strictly past-only (ts < t), so adding them introduces zero temporal or label leakage
and does not require rebuilding the Parquet feature cache.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

HASHED_G1_CAT_COLS = (
    "g1_payment_format_code",
    "g1_payment_currency_code",
    "g1_receiving_currency_code",
)

RAW_CAT_COLS = (
    "cat_payment_format",
    "cat_payment_currency",
    "cat_receiving_currency",
)


def _safe_div(num: np.ndarray, den: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return (num / (den + eps)).astype(np.float32)


def _log1p_pos(arr: np.ndarray) -> np.ndarray:
    return np.log1p(np.maximum(arr, 0.0)).astype(np.float32)


def build_derived_features(data: pd.DataFrame) -> pd.DataFrame:
    """Build ratio, burst, pass-through lag, and counterparty-diversity features."""
    eps = 1e-6
    cols: dict[str, np.ndarray] = {}

    amt_paid = data["g1_amount_paid"].to_numpy(dtype=np.float32)
    amt_recv = data["g1_amount_received"].to_numpy(dtype=np.float32)
    cols["d_amt_diff"] = (amt_paid - amt_recv).astype(np.float32)
    cols["d_log_amt_diff"] = (_log1p_pos(amt_paid) - _log1p_pos(amt_recv)).astype(np.float32)
    cols["d_is_zero_amt"] = (amt_paid <= 0.0).astype(np.int8)

    # Hour cyclical encoding so midnight (23 -> 0) stays contiguous for tree splits.
    hour = data["g1_hour_of_day"].to_numpy(dtype=np.float32)
    cols["d_hour_sin"] = np.sin(2.0 * np.pi * hour / 24.0).astype(np.float32)
    cols["d_hour_cos"] = np.cos(2.0 * np.pi * hour / 24.0).astype(np.float32)

    # Counterparty diversity (repeat-counterparty proxy) and degree imbalance.
    for role in ("sender", "receiver"):
        out_deg = data[f"g2_{role}_past_out_deg"].to_numpy(dtype=np.float32)
        in_deg = data[f"g2_{role}_past_in_deg"].to_numpy(dtype=np.float32)
        uniq_out = data[f"g2_{role}_unique_out"].to_numpy(dtype=np.float32)
        uniq_in = data[f"g2_{role}_unique_in"].to_numpy(dtype=np.float32)

        cols[f"d_{role}_uniq_out_ratio"] = _safe_div(uniq_out, out_deg, 1.0)
        cols[f"d_{role}_uniq_in_ratio"] = _safe_div(uniq_in, in_deg, 1.0)
        cols[f"d_{role}_out_deg_share"] = _safe_div(out_deg, out_deg + in_deg, 1.0)
        cols[f"d_{role}_log_total_deg"] = _log1p_pos(out_deg + in_deg)
        cols[f"d_{role}_is_new"] = ((out_deg + in_deg) == 0).astype(np.int8)

        # Recency & pass-through lag (handling -1 sentinel for "no prior event").
        s_send = data[f"g2_{role}_sec_since_send"].to_numpy(dtype=np.float32)
        s_recv = data[f"g2_{role}_sec_since_recv"].to_numpy(dtype=np.float32)
        has_both = (s_send >= 0.0) & (s_recv >= 0.0)
        cols[f"d_{role}_has_send_and_recv"] = has_both.astype(np.int8)
        cols[f"d_{role}_log_sec_since_send"] = np.where(s_send >= 0.0, _log1p_pos(s_send), -1.0).astype(np.float32)
        cols[f"d_{role}_log_sec_since_recv"] = np.where(s_recv >= 0.0, _log1p_pos(s_recv), -1.0).astype(np.float32)
        # Positive means received more recently than last send (classic pass-through).
        cols[f"d_{role}_send_minus_recv_lag"] = np.where(
            has_both,
            _log1p_pos(s_send) - _log1p_pos(s_recv),
            0.0,
        ).astype(np.float32)

    # Rolling average amount, amount-vs-history ratio, flow imbalance, and velocity burst.
    for role in ("sender", "receiver"):
        for wn in ("1h", "24h", "7d"):
            in_cnt = data[f"g2_{role}_in_cnt_{wn}"].to_numpy(dtype=np.float32)
            out_cnt = data[f"g2_{role}_out_cnt_{wn}"].to_numpy(dtype=np.float32)
            in_amt = data[f"g2_{role}_in_amt_{wn}"].to_numpy(dtype=np.float32)
            out_amt = data[f"g2_{role}_out_amt_{wn}"].to_numpy(dtype=np.float32)

            avg_in = _safe_div(in_amt, in_cnt, 1.0)
            avg_out = _safe_div(out_amt, out_cnt, 1.0)
            tx_amt = amt_paid if role == "sender" else amt_recv

            cols[f"d_{role}_avg_in_{wn}"] = _log1p_pos(avg_in)
            cols[f"d_{role}_avg_out_{wn}"] = _log1p_pos(avg_out)
            cols[f"d_{role}_amt_to_avg_out_{wn}"] = _log1p_pos(_safe_div(tx_amt, avg_out, 1.0))
            cols[f"d_{role}_amt_to_avg_in_{wn}"] = _log1p_pos(_safe_div(tx_amt, avg_in, 1.0))
            cols[f"d_{role}_out_amt_share_{wn}"] = _safe_div(out_amt, in_amt + out_amt, eps)
            cols[f"d_{role}_out_cnt_share_{wn}"] = _safe_div(out_cnt, in_cnt + out_cnt, 1.0)

        # Short-vs-long burst ratios (activity spikes).
        for direction in ("in", "out"):
            c1 = data[f"g2_{role}_{direction}_cnt_1h"].to_numpy(dtype=np.float32)
            c24 = data[f"g2_{role}_{direction}_cnt_24h"].to_numpy(dtype=np.float32)
            c7 = data[f"g2_{role}_{direction}_cnt_7d"].to_numpy(dtype=np.float32)
            a1 = data[f"g2_{role}_{direction}_amt_1h"].to_numpy(dtype=np.float32)
            a24 = data[f"g2_{role}_{direction}_amt_24h"].to_numpy(dtype=np.float32)
            a7 = data[f"g2_{role}_{direction}_amt_7d"].to_numpy(dtype=np.float32)

            cols[f"d_{role}_{direction}_burst_cnt_1h_24h"] = _safe_div(c1, c24, 1.0)
            cols[f"d_{role}_{direction}_burst_cnt_24h_7d"] = _safe_div(c24, c7, 1.0)
            cols[f"d_{role}_{direction}_burst_amt_1h_24h"] = _safe_div(a1, a24, eps)
            cols[f"d_{role}_{direction}_burst_amt_24h_7d"] = _safe_div(a24, a7, eps)

    # Structural & community interaction features (if present).
    if "g5_sender_comm_size" in data.columns and "g5_receiver_comm_size" in data.columns:
        s_sz = data["g5_sender_comm_size"].to_numpy(dtype=np.float32)
        r_sz = data["g5_receiver_comm_size"].to_numpy(dtype=np.float32)
        s_den = data["g5_sender_comm_density"].to_numpy(dtype=np.float32)
        r_den = data["g5_receiver_comm_density"].to_numpy(dtype=np.float32)
        cols["d_comm_size_diff_log"] = (_log1p_pos(s_sz) - _log1p_pos(r_sz)).astype(np.float32)
        cols["d_comm_density_diff"] = (s_den - r_den).astype(np.float32)
        cols["d_both_have_comm"] = (
            (data["g5_sender_has_community"].to_numpy(dtype=np.float32) > 0.5)
            & (data["g5_receiver_has_community"].to_numpy(dtype=np.float32) > 0.5)
        ).astype(np.int8)

    if "g3_sender_fan_out" in data.columns and "g3_receiver_fan_in" in data.columns:
        cols["d_fan_product_log"] = _log1p_pos(
            data["g3_sender_fan_out"].to_numpy(dtype=np.float32)
            * data["g3_receiver_fan_in"].to_numpy(dtype=np.float32)
        )

    return pd.DataFrame(cols, index=data.index)
