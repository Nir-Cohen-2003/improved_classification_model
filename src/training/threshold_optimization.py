"""
Per-class F-beta threshold optimization for multi-label classification.

This module provides pure-numpy utilities for:
  1. Optimizing per-class decision thresholds on validation data to maximize
     F-beta (e.g., F1, F2) after score combination.
  2. Computing F-beta, precision, and recall from binary predictions.
  3. Tuning a single filter/gate threshold to hit a target recall across all
     classes (useful for early filtering stages in multi-label pipelines).

All functions operate on numpy arrays — no torch, sklearn, or other ML
framework dependencies are required.
"""

from __future__ import annotations

from typing import Dict

import numpy as np


def compute_precision_recall(
    y_pred_binary: np.ndarray,
    y_true: np.ndarray,
    zero_division: float = 0.0,
) -> tuple[float, float]:
    """Compute precision and recall for binary predictions.

    Args:
        y_pred_binary: 1-D binary predictions (0 or 1).
        y_true: 1-D binary ground-truth labels (0 or 1).
        zero_division: Value returned when a denominator is zero.

    Returns:
        Tuple of (precision, recall).

    Raises:
        ValueError: If input shapes do not match or values are not binary.
    """
    if y_pred_binary.shape != y_true.shape:
        raise ValueError(
            f"Shape mismatch: y_pred_binary.shape={y_pred_binary.shape} but "
            f"y_true.shape={y_true.shape}. Both must have identical shape."
        )

    # Validate binary values
    pred_vals = set(np.unique(y_pred_binary))
    true_vals = set(np.unique(y_true))
    if not pred_vals.issubset({0, 1}):
        raise ValueError(
            f"y_pred_binary contains non-binary values: {sorted(pred_vals)}. "
            f"Expected only 0 and 1."
        )
    if not true_vals.issubset({0, 1}):
        raise ValueError(
            f"y_true contains non-binary values: {sorted(true_vals)}. "
            f"Expected only 0 and 1."
        )

    tp = float(np.sum((y_pred_binary == 1) & (y_true == 1)))
    fp = float(np.sum((y_pred_binary == 1) & (y_true == 0)))
    fn = float(np.sum((y_pred_binary == 0) & (y_true == 1)))

    precision = tp / (tp + fp) if (tp + fp) > 0 else zero_division
    recall = tp / (tp + fn) if (tp + fn) > 0 else zero_division

    return (precision, recall)


def compute_fbeta(
    precision: float,
    recall: float,
    beta: float,
    zero_division: float = 0.0,
) -> float:
    """Compute the F-beta score from precision and recall.

    Formula:  (1 + beta^2) * (precision * recall) / (beta^2 * precision + recall)

    Args:
        precision: Precision value.
        recall: Recall value.
        beta: Weighting factor (beta=1 -> F1, beta=2 -> F2).
        zero_division: Value returned when the denominator is zero.

    Returns:
        The F-beta score.
    """
    beta_sq = beta * beta
    denominator = beta_sq * precision + recall

    if denominator <= 0.0:
        return zero_division

    return (1.0 + beta_sq) * (precision * recall) / denominator


def _smooth_fbeta_curve(
    fbeta_scores: np.ndarray,
    kernel_width: int = 3,
) -> np.ndarray:
    """Apply a uniform smoothing kernel to the F-beta curve.

    Pads edges with the boundary value before convolving so that the end
    points are not pulled toward zero.

    Args:
        fbeta_scores: 1-D array of F-beta values at each threshold candidate.
        kernel_width: Length of the uniform smoothing kernel (odd).

    Returns:
        Smoothed 1-D array of the same length as ``fbeta_scores``.
    """
    pad_width = kernel_width // 2  # floor division for odd kernel
    kernel = np.ones(kernel_width) / kernel_width
    padded = np.pad(fbeta_scores, pad_width=pad_width, mode="edge")
    smoothed = np.convolve(padded, kernel, mode="same")
    # Trim padding
    return smoothed[pad_width:-pad_width]


def optimize_per_class_thresholds(
    combined_scores: np.ndarray,
    y_true: np.ndarray,
    beta: float,
    per_class: bool = True,
    grid_points: int = 101,
    smoothing: bool = True,
) -> Dict[str, float]:
    """Optimise per-class decision thresholds on validation data.

    For each class, sweeps candidate thresholds from 0.01 to 0.99 and selects
    the threshold that maximises the (optionally smoothed) F-beta score.

    Args:
        combined_scores: Array of shape ``(n_samples, n_classes)`` — combined
            MLP + tabular scores after weighted average.
        y_true: Array of shape ``(n_samples, n_classes)`` — binary ground-truth
            labels.
        beta: F-beta weighting factor (beta=1 -> F1, beta=2 -> F2).
        per_class: If ``True`` (default), return a dict of per-class thresholds
            keyed by class index string. If ``False``, a single threshold is
            optimised over the flattened predictions and stored under key
            ``"0"``.
        grid_points: Number of candidate thresholds to sweep between 0.01
            and 0.99.
        smoothing: If ``True``, apply a uniform Parzen-window (kernel width 3)
            to the F-beta curve before selecting the argmax.

    Returns:
        Dictionary mapping class-name keys (``f"{class_idx}"``) to optimal
        threshold values.

    Raises:
        ValueError: If ``combined_scores`` and ``y_true`` shapes do not match.
    """
    if combined_scores.shape != y_true.shape:
        raise ValueError(
            f"Shape mismatch: combined_scores.shape={combined_scores.shape} but "
            f"y_true.shape={y_true.shape}. Both must have identical shape "
            f"(n_samples, n_classes)."
        )

    threshold_candidates = np.linspace(0.01, 0.99, grid_points, dtype=np.float64)
    n_classes = 1 if not per_class else combined_scores.shape[1]

    if not per_class:
        # Flatten all samples & classes for a single global threshold search
        flat_scores = combined_scores.ravel()
        flat_true = y_true.ravel()
        fbeta_curve = np.empty(grid_points, dtype=np.float64)

        for i, thr in enumerate(threshold_candidates):
            preds = (flat_scores >= thr).astype(np.int64)
            prec, rec = compute_precision_recall(preds, flat_true)
            fbeta_curve[i] = compute_fbeta(prec, rec, beta=beta)

        if smoothing:
            fbeta_curve = _smooth_fbeta_curve(fbeta_curve, kernel_width=3)

        best_idx = int(np.argmax(fbeta_curve))
        # Tie-breaking: if multiple thresholds give same max, pick lowest
        max_val = fbeta_curve[best_idx]
        tied = np.where(np.isclose(fbeta_curve, max_val))[0]
        best_idx = int(tied[0])  # lowest index = lowest threshold

        return {"0": float(threshold_candidates[best_idx])}

    # Per-class optimisation
    thresholds: Dict[str, float] = {}
    n_samples, n_classes = combined_scores.shape

    for c in range(n_classes):
        class_scores = combined_scores[:, c]
        class_true = y_true[:, c]
        fbeta_curve = np.empty(grid_points, dtype=np.float64)

        for i, thr in enumerate(threshold_candidates):
            preds = (class_scores >= thr).astype(np.int64)
            prec, rec = compute_precision_recall(preds, class_true)
            fbeta_curve[i] = compute_fbeta(prec, rec, beta=beta)

        if smoothing:
            fbeta_curve = _smooth_fbeta_curve(fbeta_curve, kernel_width=3)

        best_idx = int(np.argmax(fbeta_curve))
        max_val = fbeta_curve[best_idx]
        tied = np.where(np.isclose(fbeta_curve, max_val))[0]
        best_idx = int(tied[0])  # lowest index = more conservative recall

        thresholds[str(c)] = float(threshold_candidates[best_idx])

    return thresholds


def tune_filter_threshold(
    mlp_scores: np.ndarray,
    y_true: np.ndarray,
    target_recall: float,
    beta: float = 2.0,
    grid_points: int = 101,
) -> float:
    """Tune a filter/gate threshold to hit a target recall across all classes.

    Sweeps thresholds from 0.01 to 1.00 and finds the threshold that achieves
    at least ``target_recall`` overall recall (micro-averaged across all
    classes) while maximising F-beta as a tie-breaker.

    Args:
        mlp_scores: Array of shape ``(n_samples, n_classes)`` — MLP
            probabilities.
        y_true: Array of shape ``(n_samples, n_classes)`` — binary ground-truth
            labels.
        target_recall: Target recall value (e.g., 0.95). Must be in (0, 1].
        beta: F-beta weighting used for tie-breaking among thresholds that
            meet the target recall.
        grid_points: Number of candidate thresholds to sweep between 0.01
            and 1.00.

    Returns:
        The selected threshold value.

    Raises:
        ValueError: If ``mlp_scores`` and ``y_true`` shapes do not match, or
            if ``target_recall`` is not in (0, 1].
    """
    if mlp_scores.shape != y_true.shape:
        raise ValueError(
            f"Shape mismatch: mlp_scores.shape={mlp_scores.shape} but "
            f"y_true.shape={y_true.shape}. Both must have identical shape "
            f"(n_samples, n_classes)."
        )

    if not 0.0 < target_recall <= 1.0:
        raise ValueError(
            f"target_recall must be in (0, 1], got {target_recall}."
        )

    threshold_candidates = np.linspace(0.01, 1.0, grid_points, dtype=np.float64)

    best_threshold = float(threshold_candidates[0])  # fallback: most lenient
    best_fbeta = -1.0
    found_valid = False

    # Flatten once for micro-averaged computation
    flat_true = y_true.ravel()
    total_positives = float(flat_true.sum())

    for thr in threshold_candidates:
        flat_preds = (mlp_scores.ravel() >= thr).astype(np.int64)

        # Overall recall across all classes (micro)
        tp = float(((flat_preds == 1) & (flat_true == 1)).sum())
        recall = tp / total_positives if total_positives > 0 else 0.0

        if recall >= target_recall:
            prec, rec = compute_precision_recall(flat_preds, flat_true)
            fbeta_val = compute_fbeta(prec, rec, beta=beta)
            if fbeta_val > best_fbeta:
                best_fbeta = fbeta_val
                best_threshold = float(thr)
                found_valid = True

    if not found_valid:
        # No threshold hits target recall — return the most lenient threshold
        # (lowest) so the filter is as permissive as possible.
        return float(threshold_candidates[0])

    return best_threshold
