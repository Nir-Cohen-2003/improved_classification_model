"""Deterministic validation-only calibration of binary probabilities."""
from __future__ import annotations
from typing import Any
import numpy as np


# Calibration deliberately uses a fixed grid rather than every observed
# probability. This keeps the search bounded for large validation sets.
_THRESHOLD_CANDIDATES = np.arange(1001, dtype=float) / 1000.0


def calibrate_threshold(labels: np.ndarray, probabilities: np.ndarray, mask: np.ndarray | None = None, *, beta: float, class_ids: np.ndarray | None = None) -> dict[str, Any]:
    """Choose one threshold maximizing unweighted fixed-class macro F-beta."""
    y = np.asarray(labels); p = np.asarray(probabilities)
    if y.shape != p.shape:
        raise ValueError(f"Threshold calibration requires equal label/probability shapes, got labels={y.shape}, probabilities={p.shape}.")
    beta_value = float(beta)
    if not np.isfinite(beta_value) or beta_value <= 0:
        raise ValueError(f"Threshold calibration requires finite beta > 0, got beta={beta!r}.")
    valid = np.ones(y.shape, dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    if valid.shape != y.shape:
        raise ValueError(f"Threshold calibration mask shape must match labels, got mask={valid.shape}, labels={y.shape}.")
    if class_ids is not None:
        groups = np.asarray(class_ids)
        if y.ndim != 1 or groups.shape != y.shape:
            raise ValueError(f"class_ids must be a 1-D vector matching long-table labels; labels={y.shape}, class_ids={groups.shape}.")
        y = y[:, None]; p = p[:, None]; valid = valid[:, None]
        # Build the stable first-seen class mapping once. Repeatedly calling
        # list.index made calibration quadratic in the number of long-table
        # rows and became costly for wide fidelity validation sets.
        group_lookup: dict[Any, int] = {}
        encoded: list[int] = []
        for raw_group in groups.tolist():
            if raw_group not in group_lookup:
                group_lookup[raw_group] = len(group_lookup)
            encoded.append(group_lookup[raw_group])
        group_index = np.asarray(encoded, dtype=np.int64)
        class_count = len(group_lookup)
    else:
        if y.ndim == 1:
            y = y[:, None]; p = p[:, None]; valid = valid[:, None]
        if y.ndim != 2:
            raise ValueError(f"Threshold calibration expects 1-D or molecule-by-class 2-D arrays, got labels={y.shape}.")
        group_index = None; class_count = y.shape[1]
    valid_values = p[valid]
    if valid_values.size == 0:
        raise ValueError("Threshold calibration requires at least one valid validation cell; received zero valid cells.")
    if not np.isfinite(valid_values).all() or (valid_values < 0).any() or (valid_values > 1).any():
        bad = valid_values[~np.isfinite(valid_values) | (valid_values < 0) | (valid_values > 1)][:5]
        raise ValueError(f"Threshold calibration probabilities must be finite and in [0, 1]; bad_values={bad.tolist()!r}, count={valid_values.size}.")
    valid_labels = y[valid]
    if not np.isin(valid_labels, (0, 1)).all():
        bad = valid_labels[~np.isin(valid_labels, (0, 1))][:5]
        raise ValueError(f"Threshold calibration labels must be binary 0/1 on valid validation cells; bad_values={bad.tolist()!r}, count={valid_labels.size}.")
    # Evaluate all 1001 candidates with vectorized cumulative counts for each
    # class. A class contributes one score even when it has no valid cells,
    # preserving the fixed-class macro denominator.
    candidates = _THRESHOLD_CANDIDATES
    beta_sq = beta_value ** 2
    macro_scores = np.zeros(candidates.shape, dtype=float)
    for column in range(y.shape[1]) if group_index is None else range(class_count):
        if group_index is None:
            keep = valid[:, column]
            labels_col = y[keep, column]
            probabilities_col = p[keep, column]
        else:
            keep = valid[:, 0] & (group_index == column)
            labels_col = y[keep, 0]
            probabilities_col = p[keep, 0]
        if labels_col.size == 0:
            continue
        order = np.argsort(probabilities_col, kind="stable")
        sorted_probabilities = probabilities_col[order]
        sorted_positive = (labels_col[order] == 1).astype(np.int64)
        cumulative_positive = np.cumsum(sorted_positive, dtype=np.int64)
        total_positive = int(cumulative_positive[-1])
        first_predicted = np.searchsorted(sorted_probabilities, candidates, side="left")
        positives_before = np.zeros(first_predicted.shape, dtype=np.int64)
        nonzero = first_predicted > 0
        positives_before[nonzero] = cumulative_positive[first_predicted[nonzero] - 1]
        true_positive = total_positive - positives_before
        predicted_positive = sorted_probabilities.size - first_predicted
        false_positive = predicted_positive - true_positive
        false_negative = total_positive - true_positive
        denominator = (1.0 + beta_sq) * true_positive + beta_sq * false_negative + false_positive
        class_scores = np.divide(
            (1.0 + beta_sq) * true_positive,
            denominator,
            out=np.zeros(candidates.shape, dtype=float),
            where=denominator != 0.0,
        )
        macro_scores += class_scores
    macro_scores /= class_count
    best_score = float(np.max(macro_scores))
    # Candidates are ascending, so the final matching index implements the
    # historical largest-threshold-on-ties rule.
    best_index = int(np.flatnonzero(macro_scores == best_score)[-1])
    best_threshold = float(candidates[best_index])
    metric = "validation_macro_f1" if beta_value == 1.0 else "validation_macro_fbeta"
    return {"strategy": metric, "beta": beta_value, "threshold": best_threshold, metric: best_score, "validation_fbeta": best_score, "count": int(valid_values.size), "class_count": class_count, "candidate_count": int(candidates.size), "semantics": "unweighted fixed-class macro F-beta over formula-valid validation cells; probability >= threshold on a fixed 0.001 grid from 0 to 1 inclusive; largest threshold on ties"}


def fit_fbeta_threshold(labels: np.ndarray, probabilities: np.ndarray, mask: np.ndarray | None = None, beta: float = 1.0, class_ids: np.ndarray | None = None) -> dict[str, Any]:
    return calibrate_threshold(labels, probabilities, mask, beta=beta, class_ids=class_ids)

fit_global_threshold = fit_fbeta_threshold
find_optimal_threshold = fit_fbeta_threshold
