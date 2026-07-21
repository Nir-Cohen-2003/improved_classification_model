"""Shared native multiclass contracts for tabular classifiers."""
from __future__ import annotations

from typing import Any, Sequence
import numpy as np


def validate_target_classes(target_classes: Sequence[str], valid_classes: Sequence[str]) -> list[str]:
    if not target_classes:
        raise ValueError("training_config.target_classes must be a non-empty list for tabular classification.")
    names = list(target_classes)
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError(f"training_config.target_classes must contain non-empty strings; got {names!r}.")
    if len(set(names)) != len(names):
        raise ValueError(f"training_config.target_classes contains duplicates; got {names!r}.")
    unknown = [name for name in names if name not in valid_classes]
    if unknown:
        raise ValueError(f"Unknown configured target classes {unknown!r}; valid classes are {list(valid_classes)!r}.")
    return names


def multilabel_to_categorical(y: np.ndarray, target_names: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Apply canonical mol-annotation precedence and return labels plus valid-row mask.

    Rows with multiple positives use the first target in ``mol_annotation``'s
    canonical class order. Rows with no
    positives are invalid for fitting/metrics, but remain aligned for inference.
    """
    arr = np.asarray(y)
    if arr.ndim != 2 or arr.shape[1] != len(target_names):
        raise ValueError(f"Expected multilabel y shape (N, {len(target_names)}), got {arr.shape}.")
    positive = arr > 0.5
    valid = positive.any(axis=1)
    labels = np.full(len(arr), -1, dtype=np.int64)
    # Keep the configured matrix/output order, but resolve overlaps according
    # to the canonical class order in mol_annotation.py.
    from src.data.mol_annotation import FLAT_CLASSES
    precedence = np.argsort([FLAT_CLASSES.index(name) for name in target_names])
    labels[valid] = precedence[np.argmax(positive[valid][:, precedence], axis=1)]
    return labels, valid


def align_multiclass_probabilities(probs: np.ndarray, learned_classes: Any, n_classes: int) -> np.ndarray:
    values = np.asarray(probs)
    classes = np.asarray(learned_classes, dtype=np.int64)
    if values.ndim != 2 or values.shape[1] != len(classes):
        raise ValueError(f"Classifier returned probabilities shape {values.shape}, but learned classes are {classes.tolist()}.")
    if len(classes) != n_classes or set(classes.tolist()) != set(range(n_classes)):
        raise ValueError(f"Classifier learned classes {classes.tolist()}, expected every configured class index 0..{n_classes - 1}.")
    order = np.argsort(classes)
    return values[:, order].astype(np.float32, copy=False)


def multiclass_metrics(
    y_true: np.ndarray,
    probs: np.ndarray,
    valid: np.ndarray,
    target_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, f1_score, log_loss, precision_score, recall_score

    mask = np.asarray(valid, dtype=bool)
    target_labels = np.asarray(y_true)
    probability_values = np.asarray(probs)
    ordered_target_names = list(target_names) if target_names is not None else None
    if ordered_target_names is not None and len(ordered_target_names) != probability_values.shape[1]:
        raise ValueError(
            f"Per-class target name count {len(ordered_target_names)} does not match "
            f"probability class count {probability_values.shape[1]}."
        )

    per_class: dict[str, dict[str, Any]] = {}
    if ordered_target_names is not None:
        # Keep insertion order identical to the configured target order. The
        # records are deliberately built from Python scalars for JSON output.
        for class_index, class_name in enumerate(ordered_target_names):
            per_class[class_name] = {
                "tp": 0,
                "fp": 0,
                "tn": 0,
                "fn": 0,
                "support_positive": 0,
                "support_negative": 0,
                "precision": 0.0,
                "recall": 0.0,
                "f1": 0.0,
            }

    if not mask.any():
        result: dict[str, Any] = {"valid": False, "n_valid": 0}
        if ordered_target_names is not None:
            result["per_class"] = per_class
        return result

    yt = target_labels[mask]
    pp = probability_values[mask]
    pred = np.argmax(pp, axis=1)
    result = {
        "valid": True, "n_valid": int(mask.sum()),
        "accuracy": float(accuracy_score(yt, pred)),
        "f1_macro": float(f1_score(yt, pred, average="macro", zero_division=0)),
        "precision_macro": float(precision_score(yt, pred, average="macro", zero_division=0)),
        "recall_macro": float(recall_score(yt, pred, average="macro", zero_division=0)),
    }
    try:
        result["log_loss"] = float(log_loss(yt, pp, labels=list(range(pp.shape[1]))))
    except ValueError:
        result["log_loss"] = None

    if ordered_target_names is not None:
        for class_index, class_name in enumerate(ordered_target_names):
            true_positive = int(((yt == class_index) & (pred == class_index)).sum())
            false_positive = int(((yt != class_index) & (pred == class_index)).sum())
            true_negative = int(((yt != class_index) & (pred != class_index)).sum())
            false_negative = int(((yt == class_index) & (pred != class_index)).sum())
            support_positive = true_positive + false_negative
            support_negative = true_negative + false_positive
            precision_denominator = true_positive + false_positive
            recall_denominator = support_positive
            precision = (
                true_positive / precision_denominator if precision_denominator else 0.0
            )
            recall = true_positive / recall_denominator if recall_denominator else 0.0
            f1_denominator = 2 * true_positive + false_positive + false_negative
            f1 = 2 * true_positive / f1_denominator if f1_denominator else 0.0
            per_class[class_name] = {
                "tp": true_positive,
                "fp": false_positive,
                "tn": true_negative,
                "fn": false_negative,
                "support_positive": support_positive,
                "support_negative": support_negative,
                "precision": float(precision),
                "recall": float(recall),
                "f1": float(f1),
            }
        result["per_class"] = per_class
    return result
