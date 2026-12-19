"""Model training, validation tuning, thresholding, combiner, and optional Multi-GNN."""

from __future__ import annotations

import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve

logger = logging.getLogger(__name__)


def pick_best_f1_threshold(y_true: np.ndarray, y_prob: np.ndarray) -> Tuple[float, float]:
    """Select probability threshold on validation set maximizing minority-class (1) F1."""
    if len(y_true) == 0 or y_true.sum() == 0:
        return 0.5, 0.0

    precisions, recalls, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5, 0.0

    # precision_recall_curve returns len(thresholds) + 1 values for p, r
    p = precisions[:-1]
    r = recalls[:-1]
    denom = p + r
    f1s = np.where(denom > 0, 2.0 * p * r / denom, 0.0)
    best_idx = int(np.argmax(f1s))
    return float(thresholds[best_idx]), float(f1s[best_idx])


def apply_weighted_score_blend(
    scores: Dict[str, np.ndarray], weights: Dict[str, float]
) -> np.ndarray:
    """Combine aligned model scores with an explicit, non-negative weight map."""
    if not weights or set(weights) - set(scores):
        raise ValueError("Every blend weight must name a supplied model score array.")
    if any(not np.isfinite(weight) or weight < 0 for weight in weights.values()):
        raise ValueError("Blend weights must be finite and non-negative.")
    total = float(sum(weights.values()))
    if total <= 0:
        raise ValueError("At least one blend weight must be positive.")
    arrays = {name: np.asarray(scores[name], dtype=np.float64) for name in weights}
    lengths = {len(array) for array in arrays.values()}
    if len(lengths) != 1 or any(not np.isfinite(array).all() for array in arrays.values()):
        raise ValueError("Model scores must be finite arrays with matching lengths.")
    return sum((weight / total) * arrays[name] for name, weight in weights.items())


def select_weighted_score_blend(
    y_val: np.ndarray,
    validation_scores: Dict[str, np.ndarray],
    step: float = 0.1,
) -> Tuple[Dict[str, float], np.ndarray, float, Dict[str, float]]:
    """Choose a score blend from validation PR-AUC only; return weights and threshold."""
    names = list(validation_scores)
    if not names:
        raise ValueError("At least one validation score array is required.")
    y = np.asarray(y_val, dtype=np.int8)
    if y.size == 0 or not np.any(y == 1):
        raise ValueError("Validation labels must contain at least one positive.")
    if not np.isfinite(step) or not (0 < step <= 1):
        raise ValueError("step must be in the interval (0, 1].")
    units = int(round(1.0 / step))
    if not np.isclose(units * step, 1.0):
        raise ValueError("step must divide 1 evenly, such as 0.1 or 0.05.")

    best_weights: Dict[str, float] | None = None
    best_scores: np.ndarray | None = None
    best_ap = -1.0
    best_active_count = len(names) + 1

    def compositions(total: int, count: int, prefix: tuple[int, ...] = ()):
        if count == 1:
            yield prefix + (total,)
            return
        for value in range(total + 1):
            yield from compositions(total - value, count - 1, prefix + (value,))

    for values in compositions(units, len(names)):
        weights = {name: value / units for name, value in zip(names, values)}
        prediction = apply_weighted_score_blend(validation_scores, weights)
        ap = float(average_precision_score(y, prediction))
        active_count = sum(value > 0 for value in weights.values())
        if ap > best_ap + 1e-12 or (
            np.isclose(ap, best_ap, rtol=0.0, atol=1e-12)
            and active_count < best_active_count
        ):
            best_ap, best_weights, best_scores = ap, weights, prediction
            best_active_count = active_count

    assert best_weights is not None and best_scores is not None
    threshold, val_f1 = pick_best_f1_threshold(y, best_scores)
    return best_weights, best_scores, threshold, {"val_pr_auc": best_ap, "val_f1": val_f1}


def train_and_tune_xgboost(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    cfg_xgb: Dict[str, Any],
    seed: int = 42,
    sample_weight: Optional[np.ndarray] = None,
    full_train_class_counts: Optional[Tuple[int, int]] = None,
) -> Tuple[xgb.XGBClassifier, Dict[str, Any], float]:
    """
    Train XGBoost with scale_pos_weight, tune small hyperparameter grid on validation PR-AUC,
    and select best minority-class F1 threshold on validation.
    """
    n_pos, n_neg = (
        (int((y_train == 1).sum()), int((y_train == 0).sum()))
        if full_train_class_counts is None
        else (int(full_train_class_counts[0]), int(full_train_class_counts[1]))
    )
    scale_pos_weight = float(n_neg / max(1, n_pos))

    param_grid = cfg_xgb.get(
        "param_grid",
        [{"max_depth": 6, "learning_rate": 0.08, "subsample": 0.8, "colsample_bytree": 0.8}],
    )
    n_estimators = int(cfg_xgb.get("n_estimators", 250))
    early_stopping = int(cfg_xgb.get("early_stopping_rounds", 25))

    best_model: Optional[xgb.XGBClassifier] = None
    best_params: Dict[str, Any] = {}
    best_val_ap = -1.0

    has_val_pos = int((y_val == 1).sum()) > 0

    for params in param_grid:
        model = xgb.XGBClassifier(
            n_estimators=n_estimators,
            max_depth=int(params.get("max_depth", 6)),
            learning_rate=float(params.get("learning_rate", 0.08)),
            subsample=float(params.get("subsample", 0.8)),
            colsample_bytree=float(params.get("colsample_bytree", 0.8)),
            scale_pos_weight=scale_pos_weight,
            objective="binary:logistic",
            eval_metric="aucpr",
            tree_method="hist",
            random_state=seed,
            n_jobs=4,
            early_stopping_rounds=early_stopping if has_val_pos else None,
        )
        if has_val_pos:
            model.fit(
                X_train,
                y_train,
                eval_set=[(X_val, y_val)],
                sample_weight=sample_weight,
                verbose=False,
            )
            val_prob = model.predict_proba(X_val)[:, 1]
            val_ap = float(average_precision_score(y_val, val_prob))
        else:
            model.fit(X_train, y_train, sample_weight=sample_weight, verbose=False)
            val_ap = 0.0

        if val_ap > best_val_ap:
            best_val_ap = val_ap
            best_model = model
            best_params = dict(params)

    assert best_model is not None
    val_prob = best_model.predict_proba(X_val)[:, 1]
    best_thresh, val_f1 = pick_best_f1_threshold(y_val, val_prob)
    best_params["val_pr_auc"] = round(best_val_ap, 6)
    best_params["val_best_f1"] = round(val_f1, 6)
    best_params["threshold"] = round(best_thresh, 6)
    best_params["scale_pos_weight"] = round(scale_pos_weight, 4)

    return best_model, best_params, best_thresh


def attempt_multi_gnn_m3(
    df: pd.DataFrame,
    cfg_m3: Dict[str, Any],
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Time-boxed optional M3 runner for IBM Multi-GNN (github.com/IBM/Multi-GNN)
    in a separate virtual environment.

    Never raises: returns {'available': False, 'reason': ...} on failure so the
    main pipeline cleanly falls back to XGBoost and documents the outcome in report.md.
    """
    if not cfg_m3.get("enabled", False):
        return {"available": False, "reason": "Disabled in config.yaml (models.multi_gnn.enabled=false)."}

    t_start = time.perf_counter()
    timeout_sec = int(cfg_m3.get("timeout_seconds", 180))
    repo_url = cfg_m3.get("repo_url", "https://github.com/IBM/Multi-GNN.git")
    repo_dir = Path(cfg_m3.get("repo_dir", ".multi_gnn_repo"))
    venv_dir = Path(cfg_m3.get("venv_dir", ".venv_multignn"))

    try:
        if not repo_dir.exists():
            logger.info("Attempting time-boxed clone of IBM Multi-GNN from %s...", repo_url)
            res = subprocess.run(
                ["git", "clone", "--depth", "1", repo_url, str(repo_dir)],
                capture_output=True,
                text=True,
                timeout=min(60, timeout_sec),
            )
            if res.returncode != 0:
                reason = (
                    f"git clone failed (exit {res.returncode}): "
                    f"{(res.stderr or res.stdout).strip()[:300]}"
                )
                logger.warning("M3 Multi-GNN skipped: %s", reason)
                return {"available": False, "reason": reason}

        # Check remaining budget
        if time.perf_counter() - t_start > timeout_sec:
            return {"available": False, "reason": f"Time-box of {timeout_sec}s exceeded after clone."}

        # Create separate virtual environment if not present
        py_exe = venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        if not py_exe.exists():
            subprocess.run(
                ["python", "-m", "venv", str(venv_dir)],
                capture_output=True,
                text=True,
                timeout=60,
                check=True,
            )

        req_file = repo_dir / "requirements.txt"
        if req_file.exists():
            rem = max(15, int(timeout_sec - (time.perf_counter() - t_start)))
            pip_res = subprocess.run(
                [str(py_exe), "-m", "pip", "install", "-r", str(req_file)],
                capture_output=True,
                text=True,
                timeout=rem,
            )
            if pip_res.returncode != 0:
                reason = (
                    f"Separate venv dependency install failed against {req_file.name} "
                    f"(likely Python/CUDA/PyG version mismatch on Python 3.14): "
                    f"{(pip_res.stderr or pip_res.stdout).strip()[:300]}"
                )
                logger.warning("M3 Multi-GNN skipped: %s", reason)
                return {"available": False, "reason": reason}

        return {
            "available": False,
            "reason": "Multi-GNN repository adapter requires dataset-specific preprocessing; skipped within time-box.",
        }
    except subprocess.TimeoutExpired:
        reason = f"Multi-GNN setup/execution exceeded {timeout_sec}s time-box."
        logger.warning("M3 Multi-GNN skipped: %s", reason)
        return {"available": False, "reason": reason}
    except Exception as exc:
        reason = f"Multi-GNN setup/execution error: {type(exc).__name__}: {exc}"
        logger.warning("M3 Multi-GNN skipped: %s", reason)
        return {"available": False, "reason": reason}


def combine_predictions(
    xgb_val_prob: np.ndarray,
    xgb_test_prob: np.ndarray,
    y_val: np.ndarray,
    combiner_mode: str = "xgboost",
    gnn_result: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray, float, str, Dict[str, Any]]:
    """
    Combine XGBoost and optional GNN predictions per config combiner_mode.
    Falls back to XGBoost automatically if GNN is unavailable.
    Returns (val_prob, test_prob, threshold, effective_mode, meta).
    """
    mode = combiner_mode.lower().strip()
    gnn_ok = bool(gnn_result and gnn_result.get("available"))

    if mode in ("gnn", "blend") and not gnn_ok:
        logger.info("Combiner mode '%s' falling back to 'xgboost' (GNN unavailable).", mode)
        mode = "xgboost"

    if mode == "xgboost" or not gnn_ok:
        thresh, val_f1 = pick_best_f1_threshold(y_val, xgb_val_prob)
        return (
            xgb_val_prob,
            xgb_test_prob,
            thresh,
            "xgboost",
            {"xgb_weight": 1.0, "val_f1": val_f1},
        )

    gnn_val = np.asarray(gnn_result["val_prob"], dtype=np.float64)
    gnn_test = np.asarray(gnn_result["test_prob"], dtype=np.float64)

    if mode == "gnn":
        thresh, val_f1 = pick_best_f1_threshold(y_val, gnn_val)
        return gnn_val, gnn_test, thresh, "gnn", {"xgb_weight": 0.0, "val_f1": val_f1}

    # Blend: choose the weight on validation PR-AUC only, then apply that locked
    # weight to test scores. Keep the legacy 0.1 grid for this two-model path.
    weights, val_prob, thresh, blend_metrics = select_weighted_score_blend(
        y_val,
        {"xgboost": xgb_val_prob, "gnn": gnn_val},
        step=0.1,
    )
    test_prob = apply_weighted_score_blend(
        {"xgboost": xgb_test_prob, "gnn": gnn_test}, weights
    )
    return (
        val_prob,
        test_prob,
        thresh,
        "blend",
        {
            "xgb_weight": weights["xgboost"],
            "gnn_weight": weights["gnn"],
            **blend_metrics,
        },
    )
