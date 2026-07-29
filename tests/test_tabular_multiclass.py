from __future__ import annotations

import json

import numpy as np

from src.data.mol_annotation import FLAT_CLASSES
from src.training.tabular_multiclass import multiclass_metrics, multilabel_to_categorical


def test_per_class_counts_apply_valid_mask_and_preserve_target_order() -> None:
    labels = np.array([0, 1, 2, 0, 2])
    probs = np.eye(3, dtype=np.float32)[[0, 2, 1, 1, 2]]
    valid = np.array([True, True, True, False, True])

    metrics = multiclass_metrics(labels, probs, valid, ["class_B", "class_A", "class_C"])

    assert list(metrics["per_class"]) == ["class_B", "class_A", "class_C"]
    assert metrics["n_valid"] == 4
    assert metrics["per_class"] == {
        "class_B": {
            "tp": 1, "fp": 0, "tn": 3, "fn": 0,
            "support_positive": 1, "support_negative": 3,
            "precision": 1.0, "recall": 1.0, "f1": 1.0,
        },
        "class_A": {
            "tp": 0, "fp": 1, "tn": 2, "fn": 1,
            "support_positive": 1, "support_negative": 3,
            "precision": 0.0, "recall": 0.0, "f1": 0.0,
        },
        "class_C": {
            "tp": 1, "fp": 1, "tn": 1, "fn": 1,
            "support_positive": 2, "support_negative": 2,
            "precision": 0.5, "recall": 0.5, "f1": 0.5,
        },
    }


def test_categorical_overlap_keeps_canonical_precedence() -> None:
    first = FLAT_CLASSES[0]
    second = FLAT_CLASSES[1]
    target_names = [second, first]
    labels, valid = multilabel_to_categorical(
        np.array([[1, 1], [0, 1], [0, 0]], dtype=np.float32),
        target_names,
    )

    assert valid.tolist() == [True, True, False]
    # The canonical first class is the second configured output column.
    assert labels.tolist() == [1, 1, -1]


def test_empty_valid_mask_has_stable_per_class_schema() -> None:
    metrics = multiclass_metrics(
        np.array([0, 1]),
        np.array([[0.8, 0.2], [0.1, 0.9]], dtype=np.float32),
        np.array([False, False]),
        ["first", "second"],
    )

    assert metrics == {
        "valid": False,
        "n_valid": 0,
        "per_class": {
            "first": {
                "tp": 0, "fp": 0, "tn": 0, "fn": 0,
                "support_positive": 0, "support_negative": 0,
                "precision": 0.0, "recall": 0.0, "f1": 0.0,
            },
            "second": {
                "tp": 0, "fp": 0, "tn": 0, "fn": 0,
                "support_positive": 0, "support_negative": 0,
                "precision": 0.0, "recall": 0.0, "f1": 0.0,
            },
        },
    }


def test_per_class_metrics_are_json_serializable() -> None:
    metrics = multiclass_metrics(
        np.array([0, 1]),
        np.array([[0.9, 0.1], [0.2, 0.8]], dtype=np.float32),
        np.array([True, True]),
        ["first", "second"],
    )

    encoded = json.dumps(metrics)
    decoded = json.loads(encoded)
    assert decoded["per_class"]["first"]["tp"] == 1
    assert isinstance(decoded["per_class"]["second"]["f1"], float)
