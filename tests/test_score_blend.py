import numpy as np
import pytest

from src.models import apply_weighted_score_blend, select_weighted_score_blend


def test_validation_blender_selects_signal_and_applies_locked_weights():
    y_val = np.array([0, 1, 0, 1], dtype=np.int8)
    scores = {
        "useful": np.array([0.1, 0.9, 0.2, 0.8]),
        "noise": np.array([0.6, 0.4, 0.5, 0.3]),
    }
    weights, val_blend, threshold, metrics = select_weighted_score_blend(
        y_val, scores, step=0.5
    )

    assert weights == {"useful": 1.0, "noise": 0.0}
    np.testing.assert_allclose(val_blend, scores["useful"])
    assert 0.0 <= threshold <= 1.0
    assert metrics["val_pr_auc"] == pytest.approx(1.0)
    np.testing.assert_allclose(
        apply_weighted_score_blend(scores, weights), val_blend
    )


def test_validation_blender_rejects_invalid_or_misaligned_scores():
    with pytest.raises(ValueError, match="matching lengths"):
        apply_weighted_score_blend(
            {"a": np.array([0.1, 0.2]), "b": np.array([0.3])},
            {"a": 0.5, "b": 0.5},
        )

    with pytest.raises(ValueError, match="non-negative"):
        apply_weighted_score_blend(
            {"a": np.array([0.1])}, {"a": -1.0}
        )


def test_validation_blender_uses_validation_labels_only():
    y_val = np.array([0, 1, 0, 1], dtype=np.int8)
    weights, _, _, _ = select_weighted_score_blend(
        y_val,
        {
            "a": np.array([0.1, 0.9, 0.2, 0.8]),
            "b": np.array([0.9, 0.1, 0.8, 0.2]),
        },
        step=0.5,
    )
    assert weights == {"a": 1.0, "b": 0.0}
