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

All non-MLP backends operate on frozen encoder embeddings and are fitted
outside the standard PyTorch Lightning training loop.
"""

import json
import logging
import os
import re
import uuid
import gc
import shutil
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Type, TypeVar

import numpy as np
import torch
import torch.nn as nn
import xgboost as xgb

from .head_pretrain_mlp import HeadPretrainMLP
from ..configs.definitions import MLPHeadConfig

logger = logging.getLogger(__name__)

T = TypeVar("T", bound="ClassifierBackend")


class ClassifierBackend(ABC):
    """Abstract base class for classifier backends.

    All backends must implement fit, predict_proba, save, and load.
    This provides a uniform interface so the training pipeline can
    treat MLP, XGBoost, RF, TabPFN, TabICL, and TabFM identically.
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
        device: str | torch.device | None = None,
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
        if device is not None:
            requested = torch.device(device)
            if requested.type == "cuda" and not torch.cuda.is_available():
                raise RuntimeError(f"MLP requested unavailable device={str(requested)!r}; torch.cuda.is_available()={torch.cuda.is_available()!r}.")
            self.to(requested)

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


class _MaskedNumpyDataIter(xgb.DataIter):
    """Resettable masked iterator retaining the full host array."""

    def __init__(
        self,
        X: np.ndarray,
        y: np.ndarray,
        mask: np.ndarray,
        batch_size: int,
        cache_prefix: Optional[Path],
        class_name: str,
        array_backend: str = "numpy",
    ) -> None:
        if X.ndim != 2 or X.dtype != np.float32 or not X.flags.c_contiguous:
            raise ValueError(
                f"XGBoost class={class_name!r} requires contiguous float32 X with ndim=2; "
                f"shape={X.shape}, dtype={X.dtype}, contiguous={X.flags.c_contiguous}."
            )
        if y.ndim != 1 or len(y) != len(X):
            raise ValueError(
                f"XGBoost class={class_name!r} labels must be rank-1 and match X rows; "
                f"X_shape={X.shape}, y_shape={y.shape}, lengths=({len(X)}, {len(y)})."
            )
        if mask.ndim != 1 or len(mask) != len(X) or mask.dtype != bool:
            raise ValueError(
                f"XGBoost class={class_name!r} mask must be rank-1 bool matching X; "
                f"X_shape={X.shape}, mask_shape={mask.shape}, mask_dtype={mask.dtype}."
            )
        if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size <= 0:
            raise ValueError(f"XGBoost class={class_name!r} batch_size must be a positive int, got {batch_size!r}.")
        selected = np.flatnonzero(mask).astype(np.int64, copy=False)
        if len(selected) == 0:
            raise ValueError(f"XGBoost class={class_name!r} selected zero rows from mask shape={mask.shape}.")
        selected_y = y[selected]
        if not np.all(np.isin(selected_y, (0, 1))):
            bad = selected_y[~np.isin(selected_y, (0, 1))]
            raise ValueError(
                f"XGBoost class={class_name!r} selected labels are not binary; "
                f"selected_count={len(selected)}, offending_values={bad[:10].tolist()!r}."
            )
        self.X = X
        self.y = y
        self.selected = selected
        self.batch_size = batch_size
        self.class_name = class_name
        self._cursor = 0
        self.cache_prefix = cache_prefix
        self.array_backend = array_backend
        if array_backend == "cupy":
            try:
                import cupy as cp
                self._array_module = cp
            except Exception as exc:
                raise RuntimeError(
                    "XGBoost CUDA external-memory requires a usable Pixi-managed CuPy installation; "
                    f"import failed with {type(exc).__name__}: {exc}"
                ) from exc
            super().__init__(cache_prefix=str(cache_prefix), release_data=True, on_host=True, min_cache_page_bytes=0)
        elif array_backend == "numpy":
            self._array_module = np
            super().__init__()
        else:
            raise ValueError(f"XGBoost class={class_name!r} received unsupported iterator array_backend={array_backend!r}.")

    def reset(self) -> None:
        self._cursor = 0

    def next(self, input_data: Any) -> bool:
        if self._cursor >= len(self.selected):
            return False
        start = self._cursor
        stop = min(start + self.batch_size, len(self.selected))
        rows = self.selected[start:stop]
        batch_X = self.X[rows]
        batch_y = self.y[rows].astype(np.float32, copy=True)
        if not np.isfinite(batch_X).all():
            bad = np.argwhere(~np.isfinite(batch_X))[:10].tolist()
            raise ValueError(
                f"XGBoost class={self.class_name!r} emitted non-finite features; "
                f"batch_range=({start}, {stop}), bad_positions={bad!r}."
            )
        if self.array_backend == "cupy":
            batch_X = self._array_module.asarray(batch_X)
            batch_y = self._array_module.asarray(batch_y)
        input_data(data=batch_X, label=batch_y)
        self._cursor = stop
        return True


def _cleanup_xgboost_cache(owned_cache_dir: Path) -> None:
    """Remove exactly the UUID-specific cache directory owned by one fit."""
    if owned_cache_dir.exists():
        shutil.rmtree(owned_cache_dir)


class XGBoostClassifierBackend(ClassifierBackend):
    """Native XGBoost 3.3 external-memory classifier with host cache."""

    def __init__(self, params: Optional[Dict[str, Any]] = None, *, num_boost_round: Optional[int] = None, external_memory: Optional[Dict[str, Any]] = None):
        self.params = dict(params or {})
        self.num_boost_round = num_boost_round
        self.external_memory = dict(external_memory or {})
        self.model: Optional[Any] = None
        self._normalize_params()

    def _normalize_params(self) -> None:
        if "n_estimators" in self.params:
            raise ValueError(f"XGBoost native params contain unsupported n_estimators={self.params['n_estimators']!r}; use xgboost_num_boost_round.")
        self.predict_batch_size = self.params.pop("predict_batch_size", None)
        if "random_state" in self.params:
            if "seed" in self.params and self.params["seed"] != self.params["random_state"]:
                raise ValueError(f"XGBoost params contain conflicting random_state={self.params['random_state']!r} and seed={self.params['seed']!r}.")
            self.params["seed"] = self.params.pop("random_state")

    @staticmethod
    def _is_cuda_oom(exc: BaseException) -> bool:
        """Recognize typed CUDA OOMs without classifying generic failures as OOMs."""
        current: Optional[BaseException] = exc
        while current is not None:
            exception_type = type(current)
            module = exception_type.__module__.lower()
            name = exception_type.__name__.lower()
            text = str(current).lower()
            # CuPy 14 exposes this as cupy.cuda.memory.OutOfMemoryError; its
            # class name does not contain ``cupy``, so inspect module and name.
            if module == "cupy.cuda.memory" and name == "outofmemoryerror":
                return True
            # XGBoost wraps CUDA allocation failures in XGBoostError. Restrict
            # text matching to that typed error rather than arbitrary errors
            # whose message happens to mention CUDA or memory.
            if module.startswith("xgboost") and name == "xgboosterror":
                cuda = "cuda" in text
                oom = any(token in text for token in ("out of memory", "outofmemory", "allocation failed", "alloc failed"))
                if cuda and oom:
                    return True
            current = current.__cause__ or current.__context__
        return False

    def _fit_attempt(self, X, y, mask, cache_root, class_name, *, device, attempt_id):
        safe_class = re.sub(r"[^A-Za-z0-9_.-]+", "_", class_name).strip("._") or "class"
        owned_cache_dir = None
        iterator = None
        dtrain = None
        prefix = None
        try:
            batch_size = int(self.external_memory["batch_size"])
            if device == "cuda":
                owned_cache_dir = cache_root / f"{safe_class}.{attempt_id}"
                owned_cache_dir.mkdir(parents=True, exist_ok=False)
                prefix = owned_cache_dir / f"{safe_class}.{attempt_id}"
                iterator = _MaskedNumpyDataIter(X, y, mask, batch_size, prefix, class_name, "cupy")
                matrix_kwargs: Dict[str, Any] = {"max_bin": int(self.params["max_bin"]), "cache_host_ratio": float(self.external_memory["cache_host_ratio"])}
                if self.external_memory.get("max_quantile_batches") is not None:
                    matrix_kwargs["max_quantile_batches"] = self.external_memory["max_quantile_batches"]
                dtrain = xgb.ExtMemQuantileDMatrix(iterator, **matrix_kwargs)
                params = dict(self.params)
                params["device"] = "cuda"
                model = xgb.train(params, dtrain, num_boost_round=self.num_boost_round)
            else:
                iterator = _MaskedNumpyDataIter(X, y, mask, batch_size, None, class_name, "numpy")
                dtrain = xgb.QuantileDMatrix(iterator, max_bin=int(self.params["max_bin"]))
                params = dict(self.params)
                params["device"] = "cpu"
                model = xgb.train(params, dtrain, num_boost_round=self.num_boost_round)
            return model, {"attempt_id": attempt_id, "device": device, "iterator_backend": "cupy" if device == "cuda" else "numpy", "cache_prefix": str(prefix) if prefix else None, "status": "succeeded"}
        finally:
            dtrain = None
            iterator = None
            gc.collect()
            if device == "cuda":
                try:
                    import cupy as cp
                    cp.get_default_memory_pool().free_all_blocks()
                    cp.get_default_pinned_memory_pool().free_all_blocks()
                except (ImportError, AttributeError):
                    pass
            if owned_cache_dir is not None:
                _cleanup_xgboost_cache(owned_cache_dir)

    def fit(self, X: np.ndarray, y: np.ndarray, **kwargs: Any) -> None:
        try:
            mask = kwargs.pop("mask")
            cache_root = Path(kwargs.pop("cache_root"))
            class_name = kwargs.pop("class_name")
        except KeyError as exc:
            raise TypeError("XGBoost external-memory fit requires full X plus mask, cache_root, and class_name; " f"missing keyword={exc.args[0]!r}, received keys={sorted(kwargs)!r}.") from exc
        if y.ndim != 1:
            raise ValueError(f"XGBoost class={class_name!r} requires one binary label vector, got y_shape={y.shape}.")
        if self.num_boost_round is None or self.num_boost_round <= 0:
            raise ValueError(f"XGBoost class={class_name!r} requires positive num_boost_round, got {self.num_boost_round!r}.")
        if self.external_memory.get("on_host") is not True or self.external_memory.get("min_cache_page_bytes") != 0:
            raise ValueError(f"XGBoost class={class_name!r} requires on_host=True and min_cache_page_bytes=0, got {self.external_memory!r}.")
        cache_host_ratio = self.external_memory.get("cache_host_ratio")
        if isinstance(cache_host_ratio, bool) or not isinstance(cache_host_ratio, (int, float)) or float(cache_host_ratio) != 1.0:
            raise ValueError(
                f"XGBoost class={class_name!r} requires cache_host_ratio exactly 1.0 for host-RAM caching; "
                f"observed external_memory.cache_host_ratio={cache_host_ratio!r}, external_memory={self.external_memory!r}."
            )
        cache_root.mkdir(parents=True, exist_ok=True)
        selected_count = int(np.asarray(mask, dtype=bool).sum())
        cuda_id = uuid.uuid4().hex
        try:
            self.model, cuda_outcome = self._fit_attempt(X, y, mask, cache_root, class_name, device="cuda", attempt_id=cuda_id)
            self.execution_outcome = {"requested_device": "cuda", "effective_device": "cuda", "fallback_policy": self.external_memory["cuda_oom_fallback"], "fallback_used": False, "selected_count": selected_count, "cuda": cuda_outcome}
        except Exception as exc:
            oom = self._is_cuda_oom(exc)
            policy = self.external_memory["cuda_oom_fallback"]
            if not oom or policy != "cpu":
                raise RuntimeError(f"XGBoost CUDA attempt failed for class={class_name!r}, selected_count={selected_count}, attempt_id={cuda_id}, oom_classified={oom!r}, fallback_policy={policy!r}: {exc}") from exc
            logger.warning("XGBoost CUDA OOM for class=%r selected_count=%d attempt_id=%s; retrying once on CPU", class_name, selected_count, cuda_id)
            cpu_id = uuid.uuid4().hex
            try:
                self.model, cpu_outcome = self._fit_attempt(X, y, mask, cache_root, class_name, device="cpu", attempt_id=cpu_id)
            except Exception as cpu_exc:
                raise RuntimeError(f"XGBoost CUDA OOM then CPU retry failed for class={class_name!r}, cuda_attempt_id={cuda_id}, cpu_attempt_id={cpu_id}: {cpu_exc}") from cpu_exc
            self.execution_outcome = {"requested_device": "cuda", "effective_device": "cpu", "fallback_policy": policy, "fallback_used": True, "fallback_category": "cuda_oom", "fallback_reason": str(exc), "selected_count": selected_count, "cuda": {"attempt_id": cuda_id, "device": "cuda", "status": "cuda_oom"}, "cpu": cpu_outcome}

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("XGBoost backend has not been fitted yet.")
        if X.ndim != 2 or X.dtype != np.float32:
            raise ValueError(f"XGBoost prediction requires rank-2 float32 X, got shape={X.shape}, dtype={X.dtype}.")
        batch_size = int(self.predict_batch_size)
        chunks = []
        for start in range(0, len(X), batch_size):
            values = np.asarray(self.model.inplace_predict(X[start:start + batch_size], validate_features=False), dtype=np.float32).reshape(-1)
            if len(values) != min(batch_size, len(X) - start) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
                raise ValueError(f"XGBoost returned invalid probabilities for rows=({start}, {start + len(values)}), values_sample={values[:10].tolist()!r}.")
            chunks.append(values)
        return np.concatenate(chunks) if chunks else np.empty(0, dtype=np.float32)

    def save(self, path: Path) -> None:
        if self.model is None:
            raise RuntimeError("Cannot save an unfitted XGBoost backend.")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path))
        meta = {
            "backend": "xgboost", "model_format": "native_booster_extmem_v1",
            "params": self.params, "num_boost_round": self.num_boost_round,
            "predict_batch_size": self.predict_batch_size,
            "xgboost_version": __import__("xgboost").__version__,
            "external_memory": self.external_memory,
            "execution_outcome": getattr(self, "execution_outcome", None),
        }
        with open(path.with_suffix(".json"), "w") as fh:
            json.dump(meta, fh, indent=2)

    @classmethod
    def load(cls, path: Path, **kwargs: Any) -> "XGBoostClassifierBackend":
        import xgboost as xgb
        meta_path = path.with_suffix(".json")
        meta: Dict[str, Any] = {}
        if meta_path.exists():
            with open(meta_path) as fh:
                meta = json.load(fh)
        params = dict(meta.get("params", {}))
        if meta.get("model_format") is None:
            # Legacy sklearn XGBClassifier UBJ is directly loadable by Booster.
            # Its wrapper-only fields cannot be passed to the native constructor.
            legacy_prediction_batch_size = meta.get("predict_batch_size", params.pop("predict_batch_size", 32768))
            if legacy_prediction_batch_size is None:
                raise ValueError(
                    f"Legacy XGBoost metadata has null predict_batch_size for artifact={str(path)!r}; "
                    "add a positive predict_batch_size to the metadata or retrain."
                )
            params.pop("n_estimators", None)
            inst = cls.__new__(cls)
            inst.params = params
            inst.num_boost_round = meta.get("num_boost_round")
            inst.external_memory = dict(meta.get("external_memory", {}))
            inst.predict_batch_size = int(legacy_prediction_batch_size)
            inst.model = None
        else:
            if "predict_batch_size" not in params and "predict_batch_size" in meta:
                params["predict_batch_size"] = meta["predict_batch_size"]
            inst = cls(params, num_boost_round=meta.get("num_boost_round"), external_memory=meta.get("external_memory"))
        inst.model = xgb.Booster()
        try:
            inst.model.load_model(str(path))
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load XGBoost Booster artifact path={str(path)!r}, metadata_format={meta.get('model_format')!r}, "
                f"xgboost_version={xgb.__version__!r}. The artifact must be valid UBJ or be retrained with the native backend: {exc}"
            ) from exc
        return inst

    def get_config(self) -> Dict[str, Any]:
        return {"backend": "xgboost", "params": self.params, "num_boost_round": self.num_boost_round, "external_memory": self.external_memory, "execution_outcome": getattr(self, "execution_outcome", None)}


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
        tabpfn_kwargs = {
            "ignore_pretraining_limits": True,
            **self.tabpfn_kwargs,
            # ``device`` is resolved by the factory from tabpfn_params, so it
            # is never passed both explicitly and through **kwargs.
            "device": self.device,
        }
        if self._checkpoint_path is not None:
            # The local checkpoint path is authoritative for model selection.
            tabpfn_kwargs["model_path"] = self._checkpoint_path
        self.model = TabPFNClassifier(**tabpfn_kwargs)
        assert self.model is not None
        self.model.fit(X, y_flat, **kwargs)

    def fit_training_only(self, X: np.ndarray, y: np.ndarray) -> None:
        """Fit without evaluation, thresholding, or calibration side effects."""
        self.fit(X, y)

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
        eval_splits: Optional[list[str]] = None,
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
            eval_splits=(eval_splits if eval_splits is not None else ["train", "val", "test"]),
            predict_batch_size=predict_batch_size,
            ensemble_predictions_dir=ensemble_predictions_dir,
            backend_kwargs=self.tabpfn_kwargs,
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
        eval_splits: Optional[list[str]] = None,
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
            eval_splits=(eval_splits if eval_splits is not None else ["train", "val", "test"]),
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
        if hasattr(base_model, "to"):
            base_model = base_model.to(self.device)
        self.model = base_model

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
        eval_splits: Optional[list[str]] = None,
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
            eval_splits=(eval_splits if eval_splits is not None else ["train", "val", "test"]),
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
}


def create_classifier_backend(
    classifier_type: str,
    input_dim: int,
    num_classes: int,
    mlp_head_config: Optional[MLPHeadConfig] = None,
    xgboost_params: Optional[Dict[str, Any]] = None,
    xgboost_num_boost_round: Optional[int] = None,
    xgboost_external_memory: Optional[Dict[str, Any]] = None,
    random_forest_params: Optional[Dict[str, Any]] = None,
    tabpfn_params: Optional[Dict[str, Any]] = None,
    tabicl_params: Optional[Dict[str, Any]] = None,
    tabfm_params: Optional[Dict[str, Any]] = None,
    device: str = "cuda",
    local_checkpoint: Optional[str] = None,
) -> ClassifierBackend:
    """Factory function that instantiates the requested classifier backend.

    Args:
        classifier_type: One of ``mlp``, ``xgboost``, ``random_forest``,
            ``tabpfn``, ``tabicl``, or ``tabfm``.
        input_dim: Feature dimension (ignored for tree/tab backends).
        num_classes: Number of output classes (ignored for tree/tab
            backends because they are fitted per-class).
        mlp_head_config: Required when ``classifier_type == "mlp"``.
        xgboost_params: Optional dict forwarded to ``XGBClassifier``.
        random_forest_params: Optional dict forwarded to ``XGBRFClassifier``.
        tabpfn_params: Optional dict forwarded to ``TabPFNClassifier``.
        tabicl_params: Optional dict forwarded to ``TabICLClassifier``.
        tabfm_params: Optional dict forwarded to ``TabFMClassifier``.
        device: CUDA/CPU device for GPU-backed backends.
        local_checkpoint: Optional local model path. A ``.ckpt`` file is
            accepted by TabPFN and TabICL, a ``.safetensors`` file by TabPFN,
            and a directory by TabFM. When omitted, backend defaults apply.

    Returns:
        Instantiated ``ClassifierBackend``.

    Raises:
        ValueError: If ``classifier_type`` is unknown or required config is missing.
    """
    if local_checkpoint is not None:
        local_checkpoint = os.path.expanduser(local_checkpoint)
        is_file = os.path.isfile(local_checkpoint)
        is_dir = os.path.isdir(local_checkpoint)
        if not os.path.exists(local_checkpoint):
            raise ValueError(
                f"local_checkpoint path does not exist: {local_checkpoint!r}; "
                f"exists=False, is_file={is_file}, is_dir={is_dir}. Expected an "
                f"existing '.ckpt' or '.safetensors' file, or a directory."
            )

        suffix = Path(local_checkpoint).suffix.lower()
        if is_file and suffix == ".ckpt":
            detected_format = ".ckpt file"
            compatible_set = {"tabpfn", "tabicl"}
        elif is_file and suffix == ".safetensors":
            detected_format = ".safetensors file"
            compatible_set = {"tabpfn"}
        elif is_dir:
            detected_format = "directory"
            compatible_set = {"tabfm"}
        else:
            raise ValueError(
                f"Cannot auto-detect checkpoint format from path "
                f"{local_checkpoint!r}; exists=True, is_file={is_file}, "
                f"is_dir={is_dir}, suffix={suffix!r}. Expected a '.ckpt' file "
                f"for TabPFN/TabICL, a '.safetensors' file for TabPFN, or a "
                f"directory for TabFM."
            )

        if classifier_type.lower() not in compatible_set:
            raise ValueError(
                f"local_checkpoint format {detected_format!r} (from path "
                f"{local_checkpoint!r}; is_file={is_file}, is_dir={is_dir}) is "
                f"incompatible with classifier_type {classifier_type!r}. "
                f"Compatible classifier types: {sorted(compatible_set)}."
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
        return XGBoostClassifierBackend(
            params=xgboost_params,
            num_boost_round=xgboost_num_boost_round,
            external_memory=xgboost_external_memory,
        )

    if ctype == "random_forest":
        return RandomForestClassifierBackend(params=random_forest_params)

    if ctype == "tabpfn":
        # A classifier-specific device takes precedence over the trainer's
        # runtime default. Remove it before expanding kwargs to avoid passing
        # duplicate ``device`` arguments to the backend constructor.
        tabpfn_kwargs = dict(tabpfn_params or {})
        backend_device = tabpfn_kwargs.pop("device", device)
        return TabPFNClassifierBackend(
            device=backend_device, checkpoint_path=local_checkpoint, **tabpfn_kwargs
        )

    if ctype == "tabicl":
        return TabICLClassifierBackend(
            device=device, checkpoint_path=local_checkpoint, **(tabicl_params or {})
        )

    if ctype == "tabfm":
        return TabFMClassifierBackend(
            device=device, checkpoint_path=local_checkpoint, **(tabfm_params or {})
        )

    # Should never reach here because of the registry check above
    raise ValueError(f"Unhandled classifier_type: {classifier_type}")
