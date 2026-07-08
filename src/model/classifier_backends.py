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
- tabfm: TabFM in-context classifier
- macau: Macau/SMURFF Bayesian matrix factorization (Probit)

All non-MLP backends operate on frozen encoder embeddings and are fitted
outside the standard PyTorch Lightning training loop.
"""

import json
import logging
import os
import shutil
import tempfile
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Type, TypeVar

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import norm

from .head_pretrain_mlp import HeadPretrainMLP
from ..configs.definitions import MLPHeadConfig

logger = logging.getLogger(__name__)

T = TypeVar("T", bound="ClassifierBackend")


class ClassifierBackend(ABC):
    """Abstract base class for classifier backends.

    All backends must implement fit, predict_proba, save, and load.
    This provides a uniform interface so the training pipeline can
    treat MLP, XGBoost, RF, TabPFN, TabICL, and Macau identically.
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
                "hidden_layers_sizes": self.head_config.hidden_layers_sizes,
                "use_layer_norm": self.head_config.use_layer_norm,
                "dropout": self.head_config.dropout,
            },
        }
        torch.save(payload, path)

    @classmethod
    def load(cls, path: Path, **kwargs: Any) -> "MLPClassifierBackend":
        """Restore from a file written by ``save``."""
        payload = torch.load(path, map_location="cpu", weights_only=False)
        head_cfg_dict = dict(payload["head_config"])
        # Backward compatibility: migrate old num_hidden_layers to hidden_layers_sizes
        if "num_hidden_layers" in head_cfg_dict and "hidden_layers_sizes" not in head_cfg_dict:
            input_dim = payload["input_dim"]
            n = head_cfg_dict.pop("num_hidden_layers")
            head_cfg_dict["hidden_layers_sizes"] = [input_dim] * n
        head_cfg = MLPHeadConfig(**head_cfg_dict)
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
                "hidden_layers_sizes": self.head_config.hidden_layers_sizes,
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


class MacauClassifierBackend(ClassifierBackend):
    """Macau/SMURFF Bayesian matrix factorization classifier.

    Fits one binary classifier per target class using ``smurff.TrainSession``
    with a Macau prior on rows and a Probit noise model. The input feature
    matrix (e.g. encoder embeddings or predicted fingerprints) is supplied as
    side information on the rows. Out-of-sample predictions are produced by
    ``smurff.PredictSession`` and converted from probit latent values to
    positive-class probabilities with the normal CDF.

    Notes:
        - This backend is fitted once per class, like XGBoost/RF/TabPFN.
        - ``direct=False`` (CG solver) is forced by default and should be kept
          when the side-info dimension is high (e.g. 2048-bit fingerprints).
        - The model state is persisted as an HDF5 file written by smurff.
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None):
        self.params = params or {}
        merged = {
            "num_latent": 32,
            "burnin": 200,
            "nsamples": 100,
            "direct": False,
            "verbose": 0,
            "threshold": 0.5,
            # Save every kept MCMC sample so PredictSession can average them.
            "save_freq": 1,
        }
        merged.update(self.params)
        # save_name is managed internally so save()/load() have a stable HDF5 path.
        merged.pop("save_name", None)
        self.params = merged
        self.predict_session: Optional[Any] = None
        self._hdf5_path: Optional[Path] = None
        self._n_train_samples: Optional[int] = None
        self._n_features: Optional[int] = None

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        """Fit a Macau Probit model on ``X`` (side info) and ``y`` (binary).

        Args:
            X: Feature matrix of shape (n_samples, n_features).
            y: Binary labels of shape (n_samples,) or (n_samples, 1).
        """
        import smurff

        del kwargs  # unused; kept for API compatibility

        if y.ndim > 1 and y.shape[1] > 1:
            raise ValueError(
                f"Macau backend only supports binary classification per class. "
                f"Got y shape {y.shape}. Please fit one backend per class."
            )
        y_flat = y.ravel().astype(np.float64)
        unique_labels = np.unique(y_flat)
        if not np.isin(unique_labels, [0, 1]).all():
            raise ValueError(
                f"Macau backend expects binary labels in {{0, 1}}. "
                f"Got unique values {unique_labels.tolist()}."
            )

        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(
                f"Macau backend expects a 2-D feature matrix. Got X shape {X_arr.shape}."
            )
        n_samples, n_features = X_arr.shape
        self._n_train_samples = n_samples
        self._n_features = n_features

        # smurff expects a matrix; a single target column is shape (n_samples, 1).
        Ytrain = y_flat.reshape(-1, 1)

        with tempfile.NamedTemporaryFile(suffix=".hdf5", delete=False) as fh:
            self._hdf5_path = Path(fh.name)

        threshold = float(self.params["threshold"])
        session = smurff.TrainSession(
            priors=["macau", "normal"],
            num_latent=int(self.params["num_latent"]),
            burnin=int(self.params["burnin"]),
            nsamples=int(self.params["nsamples"]),
            verbose=int(self.params["verbose"]),
            threshold=threshold,
            save_name=str(self._hdf5_path),
            save_freq=int(self.params["save_freq"]),
        )
        session.addTrainAndTest(Ytrain, None, smurff.ProbitNoise(threshold))
        session.addSideInfo(0, X_arr, direct=bool(self.params["direct"]))
        session.run()

        self.predict_session = session.makePredictSession()

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict positive-class probabilities for ``X``.

        Args:
            X: Feature matrix of shape (n_samples, n_features).

        Returns:
            Probabilities of shape (n_samples,) as float32.
        """
        if self.predict_session is None:
            raise RuntimeError("Macau backend has not been fitted or loaded yet.")

        X_arr = np.asarray(X, dtype=np.float64)
        if X_arr.ndim != 2:
            raise ValueError(
                f"Macau backend expects a 2-D feature matrix. Got X shape {X_arr.shape}."
            )

        # Predict the single target column (index 0) for new rows with side info X.
        per_sample = self.predict_session.predict((X_arr, 0))
        if not per_sample:
            return np.zeros(len(X_arr), dtype=np.float32)

        # Stack MCMC samples to (n_samples, n_mcmc).
        preds = np.stack([np.asarray(p).ravel() for p in per_sample], axis=1)
        mean = preds.mean(axis=1)
        var = preds.var(axis=1, ddof=0)

        # Convert probit latent values to positive-class probabilities.
        probs = norm.cdf(mean / np.sqrt(1.0 + var))
        return probs.astype(np.float32)

    def save(self, path: Path) -> None:
        """Persist the fitted Macau model as an HDF5 file plus JSON metadata."""
        if self._hdf5_path is None or not self._hdf5_path.exists():
            raise RuntimeError(
                "Cannot save an unfitted Macau backend (no HDF5 checkpoint found)."
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        dest = path.with_suffix(".hdf5")
        shutil.copy2(self._hdf5_path, dest)
        meta = {"backend": "macau", "params": self.params}
        meta_path = path.with_suffix(".json")
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, indent=2)
        # Point to the persistent copy so the in-memory session remains usable.
        self._hdf5_path = dest

    @classmethod
    def load(cls, path: Path, **kwargs: Any) -> "MacauClassifierBackend":
        """Load a previously saved Macau backend."""
        import smurff

        del kwargs  # unused; kept for API compatibility

        meta_path = path.with_suffix(".json")
        if meta_path.exists():
            with open(meta_path, "r") as fh:
                meta = json.load(fh)
            params = meta.get("params", {})
        else:
            params = {}
        inst = cls(params)
        hdf5_path = path.with_suffix(".hdf5")
        if not hdf5_path.exists():
            raise FileNotFoundError(
                f"Macau backend HDF5 file not found at {hdf5_path}."
            )
        inst._hdf5_path = hdf5_path
        inst.predict_session = smurff.PredictSession(str(hdf5_path))
        return inst

    def get_config(self) -> Dict[str, Any]:
        return {"backend": "macau", "params": self.params}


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

    def __init__(self, device: str = "cuda", checkpoint_path: Optional[str] = None, **tabpfn_kwargs: Any):
        self.device = device
        self._checkpoint_path = checkpoint_path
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
        if self._checkpoint_path is not None:
            tabpfn_kwargs["model_path"] = self._checkpoint_path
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
            checkpoint_path=self._checkpoint_path,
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

    def __init__(self, device: str = "cuda", checkpoint_path: Optional[str] = None, **tabicl_kwargs: Any):
        self.device = device
        self._checkpoint_path = checkpoint_path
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

        # Ensure a .ckpt file exists — TabICL only supports torch.load(),
        # but the user may have downloaded model.safetensors from HF.
        model_path: Optional[str] = self._checkpoint_path
        if model_path is not None and os.path.isdir(model_path) and self.tabicl_kwargs.get("checkpoint_version"):
            model_path = self._ensure_ckpt_checkpoint(
                model_path, self.tabicl_kwargs["checkpoint_version"]
            )

        tabicl_kwargs = dict(self.tabicl_kwargs)
        if model_path is not None:
            tabicl_kwargs["model_path"] = model_path
        self.model = TabICLClassifier(
            kv_cache=True, device=self.device, **tabicl_kwargs
        )
        assert self.model is not None
        self.model.fit(X, y_flat, **kwargs)

    @staticmethod
    def _ensure_ckpt_checkpoint(checkpoint_dir: str, checkpoint_version: str) -> str:
        """Convert model.safetensors → .ckpt if .ckpt is missing.

        TabICL only uses ``torch.load()`` and expects a dict with ``config``
        and ``state_dict`` keys.  This converts a safetensors file (with
        ``config`` stored as JSON in the safetensors metadata) to a torch-
        pickle ``.ckpt`` file that TabICL can consume.
        """
        ckpt_path = os.path.join(checkpoint_dir, checkpoint_version)
        st_path = os.path.join(checkpoint_dir, "model.safetensors")
        if os.path.exists(ckpt_path):
            return ckpt_path
        if not os.path.exists(st_path):
            # Neither format found — let TabICLClassifer raise its own error.
            return ckpt_path

        logger.info(
            "TabICL: converting safetensors → .ckpt at %s", ckpt_path
        )
        try:
            from safetensors import safe_open
        except ImportError:
            raise ImportError(
                "safetensors is required to convert model.safetensors to .ckpt. "
                "Install it with: pip install safetensors"
            )

        with safe_open(st_path, framework="pt", device="cpu") as f:
            header = f.metadata() or {}
            state_dict = {k: f.get_tensor(k) for k in f.keys()}

        # Reconstruct TabICL's expected checkpoint format:
        # {"config": {…}, "state_dict": {…}}
        config_dict = {}
        for key, val in header.items():
            if key == "config":
                import json
                config_dict["config"] = json.loads(val)
            else:
                config_dict[key] = val
        checkpoint = {"config": config_dict.get("config", {}), "state_dict": state_dict}
        torch.save(checkpoint, ckpt_path)
        return ckpt_path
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
            checkpoint_path=self._checkpoint_path,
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


class TabFMClassifierBackend(EnsembleClassifierBackend):
    """TabFM in-context classifier backend with ensemble support.

    Supports both single-context mode (via ``fit()`` / ``predict_proba()``)
    and negative-chunk ensemble mode (via ``fit_and_predict_ensemble()``).
    Uses the PyTorch backend variant by default.
    """

    def __init__(self, device: str = "cuda", backend_variant: str = "pytorch", checkpoint_path: Optional[str] = None, model_type: str = "classification", **tabfm_kwargs: Any):
        self.device = device
        self.backend_variant = backend_variant
        self.tabfm_kwargs = tabfm_kwargs
        self.model: Optional[Any] = None
        self.clf: Optional[Any] = None
        self._checkpoint_path = checkpoint_path

        # If a local directory is provided, ensure the expected .bin checkpoint
        # exists — the tabfm library only probes for pytorch_model.bin, but the
        # HF repo uses safetensors. Convert transparently so both formats work.
        if checkpoint_path is not None and os.path.isdir(checkpoint_path):
            self._ensure_bin_checkpoint(checkpoint_path, model_type)

        # Load the base TabFM model once
        if backend_variant == "jax":
            from tabfm import tabfm_v1_0_0_jax as tabfm_backend
        elif backend_variant == "pytorch":
            from tabfm import tabfm_v1_0_0_pytorch as tabfm_backend
        else:
            raise ValueError(
                f"Unknown TabFM backend_variant '{backend_variant}'. "
                f"Supported variants: 'pytorch', 'jax'."
            )
        base_model = tabfm_backend.load(checkpoint_path=checkpoint_path, model_type=model_type)

    @staticmethod
    def _ensure_bin_checkpoint(checkpoint_dir: str, model_type: str) -> None:
        """Convert model.safetensors → pytorch_model.bin if .bin is missing.

        The tabfm library only probes for ``pytorch_model.bin``, but the
        Hugging Face repo ``google/tabfm-1.0.0-pytorch`` distributes weights
        as ``model.safetensors``.  This method transparently converts so that
        a manually downloaded safetensors directory Just Works.
        """
        candidates = [
            os.path.join(checkpoint_dir, model_type),
            checkpoint_dir,
        ]
        for base in candidates:
            bin_path = os.path.join(base, "pytorch_model.bin")
            st_path = os.path.join(base, "model.safetensors")
            if os.path.exists(bin_path):
                return  # already have .bin, nothing to do
            if os.path.exists(st_path):
                logger.info(
                    "TabFM: converting safetensors → pytorch_model.bin at %s", bin_path
                )
                try:
                    from safetensors.torch import load_file
                except ImportError:
                    raise ImportError(
                        "safetensors is required to convert model.safetensors to "
                        "pytorch_model.bin. Install it with: pip install safetensors"
                    )
                state_dict = load_file(st_path)
                torch.save(state_dict, bin_path)
                return
        # Neither .bin nor .safetensors found — let tabfm.load() give the
        # original FileNotFoundError with its own message.
        if hasattr(base_model, "to"):
            base_model = base_model.to(self.device)
        self.model = base_model

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        from tabfm import TabFMClassifier

        if y.ndim > 1 and y.shape[1] > 1:
            raise ValueError(
                f"TabFM backend only supports binary classification per class. "
                f"Got y shape {y.shape}. Please fit one backend per class."
            )
        y_flat = y.ravel().astype(np.int64)

        # Convert X to pandas DataFrame with string column names
        import pandas as pd
        X_df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(X.shape[1])])

        self.clf = TabFMClassifier(model=self.model, **self.tabfm_kwargs)
        assert self.clf is not None
        self.clf.fit(X_df, y_flat, **kwargs)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.clf is None:
            raise RuntimeError("TabFM backend has not been fitted yet.")

        import pandas as pd
        X_df = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(X.shape[1])])
        proba = self.clf.predict_proba(X_df)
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
                "TabFM ensemble mode requires ensemble_predictions_dir. "
                "Please provide a directory to persist intermediate predictions."
            )

        result, predictions = fit_and_evaluate_ensemble(
            backend="tabfm",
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
            backend_kwargs=self.tabfm_kwargs,
            checkpoint_path=self._checkpoint_path,
        )
        return predictions, result

    def save(self, path: Path) -> None:
        import pickle

        if self.clf is None:
            raise RuntimeError("Cannot save an unfitted TabFM backend.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as fh:
            pickle.dump(self.clf, fh)
        meta = {
            "backend": "tabfm",
            "device": self.device,
            "backend_variant": self.backend_variant,
            "kwargs": self.tabfm_kwargs,
        }
        meta_path = path.with_suffix(".json")
        with open(meta_path, "w") as fh:
            json.dump(meta, fh, indent=2, default=str)

    @classmethod
    def load(cls, path: Path, **kwargs: Any) -> "TabFMClassifierBackend":
        import pickle

        device = kwargs.get("device", "cuda")
        meta_path = path.with_suffix(".json")
        backend_variant = "pytorch"
        tabfm_kwargs = {}
        if meta_path.exists():
            with open(meta_path, "r") as fh:
                meta = json.load(fh)
            device = meta.get("device", device)
            backend_variant = meta.get("backend_variant", backend_variant)
            tabfm_kwargs = meta.get("kwargs", {})
        inst = cls(device=device, backend_variant=backend_variant, **tabfm_kwargs)
        with open(path, "rb") as fh:
            inst.clf = pickle.load(fh)
        return inst

    def get_config(self) -> Dict[str, Any]:
        return {
            "backend": "tabfm",
            "device": self.device,
            "backend_variant": self.backend_variant,
            "kwargs": self.tabfm_kwargs,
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
    "tabfm": TabFMClassifierBackend,
    "macau": MacauClassifierBackend,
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
    tabfm_params: Optional[Dict[str, Any]] = None,
    macau_params: Optional[Dict[str, Any]] = None,
    device: str = "cuda",
    local_checkpoint: Optional[str] = None,
) -> ClassifierBackend:
    """Factory function that instantiates the requested classifier backend.

    Args:
        classifier_type: One of ``mlp``, ``xgboost``, ``random_forest``,
            ``tabpfn``, ``tabicl``, ``tabfm``, ``macau``.
        input_dim: Feature dimension (ignored for tree/tab/macau backends).
        num_classes: Number of output classes (ignored for tree/tab/macau
            backends because they are fitted per-class).
        mlp_head_config: Required when ``classifier_type == "mlp"``.
        xgboost_params: Optional dict forwarded to ``XGBClassifier``.
        random_forest_params: Optional dict forwarded to ``XGBRFClassifier``.
        tabpfn_params: Optional dict forwarded to ``TabPFNClassifier``.
        tabicl_params: Optional dict forwarded to ``TabICLClassifier``.
        tabfm_params: Optional dict forwarded to ``TabFMClassifier``.
        macau_params: Optional dict forwarded to ``smurff.TrainSession``.
        device: CUDA/CPU device for GPU-backed backends.

    Returns:
        Instantiated ``ClassifierBackend``.

    Raises:
        ValueError: If ``classifier_type`` is unknown or required config is missing.
    """
    if local_checkpoint is not None:
        local_checkpoint = os.path.expanduser(local_checkpoint)
        if not os.path.exists(local_checkpoint):
            raise ValueError(
                f"local_checkpoint path does not exist: {local_checkpoint!r}. "
                f"Provide a '.ckpt' file path for TabPFN/TabICL or a directory "
                f"containing model weights for TabFM."
            )
        is_ckpt = local_checkpoint.endswith(".ckpt") and os.path.isfile(local_checkpoint)
        is_dir = os.path.isdir(local_checkpoint)
        if is_ckpt:
            detected_format = "tabpfn"   # .ckpt format
        elif is_dir:
            detected_format = "tabfm"    # directory format
        else:
            raise ValueError(
                f"Cannot auto-detect checkpoint format from path "
                f"{local_checkpoint!r}. Expected a '.ckpt' file (for "
                f"TabPFN/TabICL) or a directory (for TabFM). Got: "
                f"is_file={os.path.isfile(local_checkpoint)}, "
                f"is_dir={os.path.isdir(local_checkpoint)}."
            )
        # .ckpt format is compatible with tabpfn and tabicl (both use .ckpt files).
        # directory format is compatible with tabfm (uses a directory with weights).
        ckpt_compatible = {"tabpfn", "tabicl"}
        dir_compatible = {"tabfm"}
        compatible_set = ckpt_compatible if detected_format == "tabpfn" else dir_compatible
        if classifier_type.lower() not in compatible_set:
            raise ValueError(
                f"local_checkpoint format {detected_format!r} (from path "
                f"{local_checkpoint!r}) is incompatible with classifier_type "
                f"{classifier_type!r}. Expected classifier_type in {compatible_set}."
            )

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
        return TabPFNClassifierBackend(
            device=device, checkpoint_path=local_checkpoint, **(tabpfn_params or {})
        )

    if ctype == "tabicl":
        return TabICLClassifierBackend(
            device=device, checkpoint_path=local_checkpoint, **(tabicl_params or {})
        )

    if ctype == "tabfm":
        return TabFMClassifierBackend(
            device=device, checkpoint_path=local_checkpoint, **(tabfm_params or {})
        )

    if ctype == "macau":
        return MacauClassifierBackend(params=macau_params)

    # Should never reach here because of the registry check above
    raise ValueError(f"Unhandled classifier_type: {classifier_type}")
