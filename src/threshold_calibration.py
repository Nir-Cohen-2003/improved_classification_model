"""Deterministic validation-only calibration of binary probabilities."""
from __future__ import annotations

from typing import Any

import numpy as np


def calibrate_threshold(
    labels: np.ndarray,
    probabilities: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    beta: float,
) -> dict[str, Any]:
    """Choose one threshold maximizing F-beta on valid validation cells.

    Candidates are the unique valid probabilities plus 0 and 1. Predictions
    use ``probability >= threshold``. Equal scores are resolved in favour of
    the largest threshold, making calibration deterministic and conservative.
    Invalid masked cells are deliberately ignored, including their values.
    """
    y = np.asarray(labels)
    p = np.asarray(probabilities)
    if y.shape != p.shape:
        raise ValueError(f"Threshold calibration requires equal label/probability shapes, got labels={y.shape}, probabilities={p.shape}.")
    try:
        beta_value = float(beta)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Threshold calibration requires finite beta > 0, got beta={beta!r}.") from exc
    if not np.isfinite(beta_value) or beta_value <= 0:
        raise ValueError(f"Threshold calibration requires finite beta > 0, got beta={beta!r}.")
    valid = np.ones(y.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if valid.shape != y.shape:
        raise ValueError(f"Threshold calibration mask shape must match labels, got mask={valid.shape}, labels={y.shape}.")
    yv = y[valid]
    pv = p[valid]
    if yv.size == 0:
        raise ValueError("Threshold calibration requires at least one valid validation cell; received zero valid cells.")
    if not np.isfinite(pv).all() or (pv < 0).any() or (pv > 1).any():
        bad = pv[~np.isfinite(pv) | (pv < 0) | (pv > 1)][:5]
        raise ValueError(f"Threshold calibration probabilities must be finite and in [0, 1]; bad_values={bad.tolist()!r}, count={pv.size}.")
    if not np.isin(yv, (0, 1)).all():
        bad = yv[~np.isin(yv, (0, 1))][:5]
        raise ValueError(f"Threshold calibration labels must be binary 0/1 on valid cells; bad_values={bad.tolist()!r}, count={yv.size}.")
    yv = yv.astype(np.int8, copy=False)
    candidates = np.unique(np.concatenate((pv.astype(float, copy=False), np.array([0.0, 1.0]))))
    beta_sq = beta_value ** 2
    best_threshold = 0.0
    best_score = -1.0
    for threshold in candidates:
        predicted = pv >= threshold
        tp = float(np.sum(predicted & (yv == 1)))
        fp = float(np.sum(predicted & (yv == 0)))
        fn = float(np.sum(~predicted & (yv == 1)))
        denominator = (1.0 + beta_sq) * tp + beta_sq * fn + fp
        score = 0.0 if denominator == 0.0 else (1.0 + beta_sq) * tp / denominator
        # Iterating ascending candidates and replacing on equality gives the
        # explicitly required largest-threshold tie break.
        if score > best_score or (score == best_score and threshold > best_threshold):
            best_score = float(score)
            best_threshold = float(threshold)
    return {
        "strategy": "validation_fbeta",
        "beta": beta_value,
        "threshold": best_threshold,
        "validation_fbeta": best_score,
        "count": int(yv.size),
        "candidate_count": int(candidates.size),
        "semantics": "valid masked validation cells; probability >= threshold; largest threshold on ties",
    }


def fit_fbeta_threshold(labels: np.ndarray, probabilities: np.ndarray, mask: np.ndarray | None = None, beta: float = 1.0) -> dict[str, Any]:
    """Compatibility spelling for :func:`calibrate_threshold`."""
    return calibrate_threshold(labels, probabilities, mask, beta=beta)


fit_global_threshold = fit_fbeta_threshold
find_optimal_threshold = fit_fbeta_threshold
