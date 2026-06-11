"""
Classifier backend implementations for the HRMS GNN pipeline.

This module provides a unified interface for multiple classifier backends
that can be trained on spectral encoder embeddings or pretraining head outputs.

Supported backends:
- mlp: PyTorch MLP (trainable end-to-end via Lightning)
- xgboost: XGBoost gradient boosted trees (GPU-accelerated)
- random_forest: XGBoost random forest (GPU-accelerated)
- tabpfn: TabPFN in-context classifier
- tabicl: TabICL in-context classifier

All non-MLP backends operate on frozen encoder embeddings and are fitted
outside the standard PyTorch Lightning training loop.
"""

import json
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Type, TypeVar

import numpy as np
import torch
import torch.nn as nn

from .head_pretrain_mlp import HeadPretrainMLP
from ..configs.definitions import MLPHeadConfig

logger = logging.getLogger(__name__)

T = TypeVar("T", bound="ClassifierBackend")


class ClassifierBackend(ABC):
    """Abstract base class for classifier backends.

    All backends must implement fit, predict_proba, save, and load.
    This provides a uniform interface so the training pipeline can
    treat MLP, XGBoost, RF, TabPFN, and TabICL identically.
    """

    @abstractmethod
    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        """Fit the classifier on training data.

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: Binary labels of shape (n_samples,) or (n_samples, n_classes).
            **kwargs: Backend-specific fit options.
        """
        ...

    @abstractmethod
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Probabilities of shape (n_samples,) for binary classification
            or (n_samples, n_classes) for multi-class.
        """
        ...

    @abstractmethod
    def save(self, path: Path) -> None:
        """Persist the fitted classifier to disk.

        Args:
            path: Destination file path.
        """
        ...

    @classmethod
    @abstractmethod
    def load(cls: Type[T], path: Path, **kwargs: Any) -> T:
        """Load a previously saved classifier.

        Args:
            path: File path written by save().
            **kwargs: Backend-specific load options (e.g. device).

        Returns:
            Restored classifier instance.
        """
        ...

    @abstractmethod
    def get_config(self) -> Dict[str, Any]:
        """Return a JSON-serializable dict describing this backend's config."""
        ...


class MLPClassifierBackend(nn.Module, ClassifierBackend):
    """PyTorch MLP classifier backend.

    This is a standard ``nn.Module`` so it can be trained end-to-end
    inside a PyTorch Lightning loop.  It simply wraps ``HeadPretrainMLP``.
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        head_config: MLPHeadConfig,
    ):
        nn.Module.__init__(self)
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.head_config = head_config
        self.mlp = HeadPretrainMLP(
            input_dim=input_dim,
            num_classes=num_classes,
            head_config=head_config,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Torch forward pass (returns logits)."""
        return self.mlp(x)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        """No-op for MLP – training is handled by the Lightning loop."""
        pass

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Run inference on a NumPy array and return probabilities.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Probabilities of shape (n_samples, num_classes).
        """
        self.eval()
        device = next(self.parameters()).device
        with torch.no_grad():
            tensor = torch.from_numpy(X).float().to(device)
            logits = self.forward(tensor)
            probs = torch.sigmoid(logits).cpu().numpy()
        return probs

    def save(self, path: Path) -> None:
        """Save state dict + metadata."""
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "state_dict": self.state_dict(),
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "head_config": {
                "num_layers": self.head_config.num_layers,
                "use_layer_norm": self.head_config.use_layer_norm,
                "dropout": self.head_config.dropout,
            },
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path, **kwargs: Any) -> "MLPClassifierBackend":
        """Restore from a file written by ``save``."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        head_cfg = MLPHeadConfig(**payload["head_config"])
        inst = cls(
            input_dim=payload["input_dim"],
            num_classes=payload["num_classes"],
            head_config=head_cfg,
        )
        inst.load_state_dict(payload["state_dict"])
        return inst

    def get_config(self) -> Dict[str, Any]:
        return {
            "backend": "mlp",
            "input_dim": self.input_dim,
            "num_classes": self.num_classes,
            "head_config": {
                "num_layers": self.head_config.num_layers,
                "use_layer_norm": self.head_config.use_layer_norm,
                "dropout": self.head_config.dropout,
            },
        }


class XGBoostClassifierBackend(ClassifierBackend):
    """XGBoost gradient-boosted tree classifier with GPU support.

    Uses ``xgboost.XGBClassifier`` and defaults to GPU acceleration
    when a CUDA device is available.
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.params = params or {}
        # Ensure sensible GPU defaults if the user did not override them
        merged = {
            "tree_method": "hist",
            "device": "cuda",
            "eval_metric": "logloss",
        }
        merged.update(self.params)
        self.params = merged
        self.model: Optional[Any] = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        from xgboost import XGBClassifier

        if y.ndim > 1 and y.shape[1] > 1:
            raise ValueError(
                f"XGBoost backend only supports binary classification per class. "
                f"Got y shape {y.shape}. Please fit one backend per class."
            )
        y_flat = y.ravel().astype(np.int32)
        self.model = XGBClassifier(**self.params)
        assert self.model is not None
        self.model.fit(X, y_flat, **kwargs)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("XGBoost backend has not been fitted yet.")

        batch_size = int(self.params.get("predict_batch_size", 32768))
        n_samples = X.shape[0]

        if n_samples <= batch_size:
            proba = self.model.predict_proba(X)
        else:
            chunks = []
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                chunks.append(self.model.predict_proba(X[start:end]))
            proba = np.vstack(chunks) if chunks[0].ndim == 2 else np.concatenate(chunks)

        # Return probability of the positive class
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1].astype(np.float32)
        return proba.astype(np.float32)

    def save(self, path: Path) -> None:
        if self.model is None:
            raise RuntimeError("Cannot save an unfitted XGBoost backend.")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path))
        meta = {"backend": "xgboost", "params": self.params}
        meta_path = path.with_suffix(".json")
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, indent=2)

    @classmethod
    def load(cls, path: Path, **kwargs: Any) -> "XGBoostClassifierBackend":
        from xgboost import XGBClassifier

        meta_path = path.with_suffix(".json")
        if meta_path.exists():
            with open(meta_path, "r") as fh:
                meta = json.load(fh)
            params = meta.get("params", {})
        else:
            params = {}
        inst = cls(params)
        inst.model = XGBClassifier(**inst.params)
        assert inst.model is not None
        inst.model.load_model(str(path))
        return inst

    def get_config(self) -> Dict[str, Any]:
        return {"backend": "xgboost", "params": self.params}


class RandomForestClassifierBackend(ClassifierBackend):
    """Random Forest classifier using XGBoost's ``XGBRFClassifier`` with GPU support.

    This leverages the same xgboost package (as requested) and runs on GPU
    via the ``hist`` tree method.
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.params = params or {}
        merged = {
            "tree_method": "hist",
            "device": "cuda",
            "eval_metric": "logloss",
        }
        merged.update(self.params)
        self.params = merged
        self.model: Optional[Any] = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        from xgboost import XGBRFClassifier

        if y.ndim > 1 and y.shape[1] > 1:
            raise ValueError(
                f"RandomForest backend only supports binary classification per class. "
                f"Got y shape {y.shape}. Please fit one backend per class."
            )
        y_flat = y.ravel().astype(np.int32)
        self.model = XGBRFClassifier(**self.params)
        assert self.model is not None
        self.model.fit(X, y_flat, **kwargs)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("RandomForest backend has not been fitted yet.")

        batch_size = int(self.params.get("predict_batch_size", 32768))
        n_samples = X.shape[0]

        if n_samples <= batch_size:
            proba = self.model.predict_proba(X)
        else:
            chunks = []
            for start in range(0, n_samples, batch_size):
                end = min(start + batch_size, n_samples)
                chunks.append(self.model.predict_proba(X[start:end]))
            proba = np.vstack(chunks) if chunks[0].ndim == 2 else np.concatenate(chunks)

        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1].astype(np.float32)
        return proba.astype(np.float32)

    def save(self, path: Path) -> None:
        if self.model is None:
            raise RuntimeError("Cannot save an unfitted RandomForest backend.")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path))
        meta = {"backend": "random_forest", "params": self.params}
        meta_path = path.with_suffix(".json")
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, indent=2)

    @classmethod
    def load(cls, path: Path, **kwargs: Any) -> "RandomForestClassifierBackend":
        from xgboost import XGBRFClassifier

        meta_path = path.with_suffix(".json")
        if meta_path.exists():
            with open(meta_path, "r") as fh:
                meta = json.load(fh)
            params = meta.get("params", {})
        else:
            params = {}
        inst = cls(params)
        inst.model = XGBRFClassifier(**inst.params)
        assert inst.model is not None
        inst.model.load_model(str(path))
        return inst

    def get_config(self) -> Dict[str, Any]:
        return {"backend": "random_forest", "params": self.params}


class EnsembleClassifierBackend(ClassifierBackend, ABC):
    """Abstract base for classifiers that use negative-chunk ensemble fitting.

    TabPFN and TabICL have strict context-size limits.  Rather than fitting
    once on all training data, they split in-bounds negatives into chunks,
    fit one instance per chunk (all positives + chunk of negatives), predict
    on every split with every instance, and average the probabilities.

    Subclasses must implement ``fit_and_predict_ensemble``.  The standard
    ``fit()`` / ``predict_proba()`` API remains available for single-context
    (non-ensemble) use-cases.
    """

    @abstractmethod
    def fit_and_predict_ensemble(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        pt_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        pt_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        pt_test: np.ndarray,
        class_idx: int,
        class_name: str,
        threshold: float,
        max_context_size: int,
        negatives_per_instance: int,
        seed: int,
        predict_batch_size: int,
        save_dir: Optional[Path] = None,
        ensemble_predictions_dir: Optional[Path] = None,
        **kwargs: Any,
    ) -> Tuple[Dict[str, dict], Dict[str, dict]]:
        """Fit an ensemble of classifiers and return averaged predictions + metrics.

        Returns:
            Tuple of (predictions, metrics) where:
            - ``predictions`` is a dict with keys ``train``, ``val``, ``test``.
              Each value is a dict with keys ``probs``, ``preds``, ``labels``,
              ``in_bounds``.
            - ``metrics`` is a dict with keys ``train``, ``val``, ``test``
              (when evaluated) plus ensemble metadata like ``context_size``,
              ``n_instances``.
        """
        ...


class TabPFNClassifierBackend(EnsembleClassifierBackend):
    """TabPFN in-context classifier backend with ensemble support.

    Supports both single-context mode (via ``fit()`` / ``predict_proba()``)
    and negative-chunk ensemble mode (via ``fit_and_predict_ensemble()``).
    """

    def __init__(self, device: str = "cuda", **tabpfn_kwargs: Any):
        self.device = device
        self.tabpfn_kwargs = tabpfn_kwargs
        self.model: Optional[Any] = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        from tabpfn import TabPFNClassifier

        if y.ndim > 1 and y.shape[1] > 1:
            raise ValueError(
                f"TabPFN backend only supports binary classification per class. "
                f"Got y shape {y.shape}. Please fit one backend per class."
            )
        y_flat = y.ravel().astype(np.int64)
        tabpfn_kwargs = {"ignore_pretraining_limits": True, **self.tabpfn_kwargs}
        self.model = TabPFNClassifier(
            device=self.device, **tabpfn_kwargs
        )
        assert self.model is not None
        self.model.fit(X, y_flat, **kwargs)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("TabPFN backend has not been fitted yet.")
        proba = self.model.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1].astype(np.float32)
        return proba.astype(np.float32)

    def fit_and_predict_ensemble(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        pt_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        pt_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        pt_test: np.ndarray,
        class_idx: int,
        class_name: str,
        threshold: float,
        max_context_size: int,
        negatives_per_instance: int,
        seed: int,
        predict_batch_size: int,
        save_dir: Optional[Path] = None,
        ensemble_predictions_dir: Optional[Path] = None,
        **kwargs: Any,
    ) -> Tuple[Dict[str, dict], Dict[str, dict]]:
        from src.common_tabpfn import fit_and_evaluate_ensemble

        if ensemble_predictions_dir is None:
            raise ValueError(
                "TabPFN ensemble mode requires ensemble_predictions_dir. "
                "Please provide a directory to persist intermediate predictions."
            )

        result, predictions = fit_and_evaluate_ensemble(
            backend="tabpfn",
            X_train=X_train,
            y_train=y_train,
            pt_train=pt_train,
            X_val=X_val,
            y_val=y_val,
            pt_val=pt_val,
            X_test=X_test,
            y_test=y_test,
            pt_test=pt_test,
            class_idx=class_idx,
            class_name=class_name,
            threshold=threshold,
            save_dir=save_dir,
            max_context_size=max_context_size,
            negatives_per_instance=negatives_per_instance,
            balance_ratio=1.0,  # unused in ensemble mode, kept for API compat
            seed=seed,
            device=self.device,
            eval_splits=["train", "val", "test"],
            predict_batch_size=predict_batch_size,
            ensemble_predictions_dir=ensemble_predictions_dir,
        )
        return predictions, result

    def save(self, path: Path) -> None:
        if self.model is None:
            raise RuntimeError("Cannot save an unfitted TabPFN backend.")
        from src.common_tabpfn import save_classifier

        save_classifier(self.model, path, backend="tabpfn")
        meta = {"backend": "tabpfn", "device": self.device, "kwargs": self.tabpfn_kwargs}
        meta_path = path.with_suffix(".json")
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, indent=2, default=str)

    @classmethod
    def load(cls, path: Path, **kwargs: Any) -> "TabPFNClassifierBackend":
        from src.common_tabpfn import load_classifier

        device = kwargs.get("device", "cuda")
        meta_path = path.with_suffix(".json")
        tabpfn_kwargs = {}
        if meta_path.exists():
            with open(meta_path, "r") as fh:
                meta = json.load(fh)
            device = meta.get("device", device)
            tabpfn_kwargs = meta.get("kwargs", {})
        inst = cls(device=device, **tabpfn_kwargs)
        inst.model = load_classifier(path, backend="tabpfn", device=device)
        return inst

    def get_config(self) -> Dict[str, Any]:
        return {
            "backend": "tabpfn",
            "device": self.device,
            "kwargs": self.tabpfn_kwargs,
        }


class TabICLClassifierBackend(EnsembleClassifierBackend):
    """TabICL in-context classifier backend with ensemble support.

    Supports both single-context mode (via ``fit()`` / ``predict_proba()``)
    and negative-chunk ensemble mode (via ``fit_and_predict_ensemble()``).
    """

    def __init__(self, device: str = "cuda", **tabicl_kwargs: Any):
        self.device = device
        self.tabicl_kwargs = tabicl_kwargs
        self.model: Optional[Any] = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        from tabicl import TabICLClassifier

        if y.ndim > 1 and y.shape[1] > 1:
            raise ValueError(
                f"TabICL backend only supports binary classification per class. "
                f"Got y shape {y.shape}. Please fit one backend per class."
            )
        y_flat = y.ravel().astype(np.int64)
        self.model = TabICLClassifier(
            kv_cache=True, device=self.device, **self.tabicl_kwargs
        )
        assert self.model is not None
        self.model.fit(X, y_flat, **kwargs)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("TabICL backend has not been fitted yet.")
        proba = self.model.predict_proba(X)
        if proba.ndim == 2 and proba.shape[1] >= 2:
            return proba[:, 1].astype(np.float32)
        return proba.astype(np.float32)

    def fit_and_predict_ensemble(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        pt_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
        pt_val: np.ndarray,
        X_test: np.ndarray,
        y_test: np.ndarray,
        pt_test: np.ndarray,
        class_idx: int,
        class_name: str,
        threshold: float,
        max_context_size: int,
        negatives_per_instance: int,
        seed: int,
        predict_batch_size: int,
        save_dir: Optional[Path] = None,
        ensemble_predictions_dir: Optional[Path] = None,
        **kwargs: Any,
    ) -> Tuple[Dict[str, dict], Dict[str, dict]]:
        from src.common_tabpfn import fit_and_evaluate_ensemble

        if ensemble_predictions_dir is None:
            raise ValueError(
                "TabICL ensemble mode requires ensemble_predictions_dir. "
                "Please provide a directory to persist intermediate predictions."
            )

        result, predictions = fit_and_evaluate_ensemble(
            backend="tabicl",
            X_train=X_train,
            y_train=y_train,
            pt_train=pt_train,
            X_val=X_val,
            y_val=y_val,
            pt_val=pt_val,
            X_test=X_test,
            y_test=y_test,
            pt_test=pt_test,
            class_idx=class_idx,
            class_name=class_name,
            threshold=threshold,
            save_dir=save_dir,
            max_context_size=max_context_size,
            negatives_per_instance=negatives_per_instance,
            balance_ratio=1.0,  # unused in ensemble mode, kept for API compat
            seed=seed,
            device=self.device,
            eval_splits=["train", "val", "test"],
            predict_batch_size=predict_batch_size,
            ensemble_predictions_dir=ensemble_predictions_dir,
        )
        return predictions, result

    def save(self, path: Path) -> None:
        if self.model is None:
            raise RuntimeError("Cannot save an unfitted TabICL backend.")
        from src.common_tabpfn import save_classifier

        save_classifier(self.model, path, backend="tabicl")
        meta = {"backend": "tabicl", "device": self.device, "kwargs": self.tabicl_kwargs}
        meta_path = path.with_suffix(".json")
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, indent=2, default=str)

    @classmethod
    def load(cls, path: Path, **kwargs: Any) -> "TabICLClassifierBackend":
        from src.common_tabpfn import load_classifier

        device = kwargs.get("device", "cuda")
        meta_path = path.with_suffix(".json")
        tabicl_kwargs = {}
        if meta_path.exists():
            with open(meta_path, "r") as fh:
                meta = json.load(fh)
            device = meta.get("device", device)
            tabicl_kwargs = meta.get("kwargs", {})
        inst = cls(device=device, **tabicl_kwargs)
        inst.model = load_classifier(path, backend="tabicl", device=device)
        return inst

    def get_config(self) -> Dict[str, Any]:
        return {
            "backend": "tabicl",
            "device": self.device,
            "kwargs": self.tabicl_kwargs,
        }


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------

BACKEND_REGISTRY: Dict[str, Type[ClassifierBackend]] = {
    "mlp": MLPClassifierBackend,
    "xgboost": XGBoostClassifierBackend,
    "random_forest": RandomForestClassifierBackend,
    "tabpfn": TabPFNClassifierBackend,
    "tabicl": TabICLClassifierBackend,
}


def create_classifier_backend(
    classifier_type: str,
    input_dim: int,
    num_classes: int,
    mlp_head_config: Optional[MLPHeadConfig] = None,
    xgboost_params: Optional[Dict[str, Any]] = None,
    random_forest_params: Optional[Dict[str, Any]] = None,
    tabpfn_params: Optional[Dict[str, Any]] = None,
    tabicl_params: Optional[Dict[str, Any]] = None,
    device: str = "cuda",
) -> ClassifierBackend:
    """Factory function that instantiates the requested classifier backend.

    Args:
        classifier_type: One of ``mlp``, ``xgboost``, ``random_forest``,
            ``tabpfn``, ``tabicl``.
        input_dim: Feature dimension (ignored for tree/tab backends).
        num_classes: Number of output classes (ignored for tree/tab backends
            because they are fitted per-class).
        mlp_head_config: Required when ``classifier_type == "mlp"``.
        xgboost_params: Optional dict forwarded to ``XGBClassifier``.
        random_forest_params: Optional dict forwarded to ``XGBRFClassifier``.
        tabpfn_params: Optional dict forwarded to ``TabPFNClassifier``.
        tabicl_params: Optional dict forwarded to ``TabICLClassifier``.
        device: CUDA/CPU device for GPU-backed backends.

    Returns:
        Instantiated ``ClassifierBackend``.

    Raises:
        ValueError: If ``classifier_type`` is unknown or required config is missing.
    """
    ctype = classifier_type.lower()
    if ctype not in BACKEND_REGISTRY:
        raise ValueError(
            f"Unknown classifier_type '{classifier_type}'. "
            f"Supported types: {list(BACKEND_REGISTRY.keys())}"
        )

    if ctype == "mlp":
        if mlp_head_config is None:
            raise ValueError(
                f"classifier_type='mlp' requires mlp_head_config, but got None."
            )
        return MLPClassifierBackend(
            input_dim=input_dim,
            num_classes=num_classes,
            head_config=mlp_head_config,
        )

    if ctype == "xgboost":
        return XGBoostClassifierBackend(params=xgboost_params)

    if ctype == "random_forest":
        return RandomForestClassifierBackend(params=random_forest_params)

    if ctype == "tabpfn":
        return TabPFNClassifierBackend(device=device, **(tabpfn_params or {}))

    if ctype == "tabicl":
        return TabICLClassifierBackend(device=device, **(tabicl_params or {}))

    # Should never reach here because of the registry check above
    raise ValueError(f"Unhandled classifier_type: {classifier_type}")
