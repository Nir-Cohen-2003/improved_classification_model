import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Any, Optional, Literal, cast

# Base formula elements (11 dims, example values)
NORM_VEC_FORMULA_ELEMENTS = torch.tensor([105, 57, 13, 24, 27, 1, 4, 6, 10, 4, 4], dtype=torch.float32) 
MAX_DBE_VAL = torch.tensor([33.0], dtype=torch.float32) 

class BaseFeaturizer(nn.Module):
    """
    Featurizes ONLY (formula counts [+ optional DBE]) and nothing else.
    External code is responsible for:
      - Direction (edge) one-hot
      - Intensity, energy, ion-mode, charge, etc. passthrough
    Expected input to forward():
      include_dbe = False -> shape (N, formula_length)
      include_dbe = True  -> shape (N, formula_length + 1) with DBE last
    """
    def __init__(
        self,
        formula_length: int,
        norm_vec_formula_elements: torch.Tensor,
        max_dbe_val: torch.Tensor,
        include_dbe: bool):
        super().__init__()
        if formula_length <= 0:
            raise ValueError("formula_length must be positive")
        if norm_vec_formula_elements.ndim != 1 or norm_vec_formula_elements.shape[0] != formula_length:
            raise ValueError("norm_vec_formula_elements length mismatch")
        self.formula_length = formula_length
        self.include_dbe = include_dbe
        # Register as non-persistent buffers so they follow the module's
        # device (``.to``/``.cuda``) without polluting the state dict — they
        # are deterministic constants reconstructed from config at init time.
        self.register_buffer(
            "norm_vec_formula_elements",
            norm_vec_formula_elements.float(),
            persistent=False,
        )
        max_dbe_scalar = max_dbe_val.reshape(-1)[0]
        self.register_buffer("max_dbe_val", max_dbe_scalar.float(), persistent=False)
        # Precompute Python scalars once so the forward path is free of
        # ``.item()`` calls (which cause torch.compile graph breaks).
        self._max_vals: list[int] = [int(v) for v in norm_vec_formula_elements.tolist()]
        self._max_dbe: float = float(max_dbe_scalar.item())

    # Component embedding hooks implemented by subclasses
    def embed_formula_component(self, x: torch.Tensor, component_idx: int, max_val: int) -> torch.Tensor:
        raise NotImplementedError
    def embed_dbe_component(self, x: torch.Tensor, max_val: float) -> torch.Tensor:
        raise NotImplementedError

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim not in (2, 3):
            raise ValueError(
                f"Expected 2D or 3D tensor, got shape {features.shape} with ndim={features.ndim}. "
                f"2D input is (N, formula_length[+1]) for graph nodes; "
                f"3D input is (B, L, formula_length[+1]) for token batches."
            )
        expected_cols = self.formula_length + (1 if self.include_dbe else 0)
        if features.shape[-1] != expected_cols:
            raise ValueError(
                f"Featurizer expected {expected_cols} columns (formula_length={self.formula_length}, "
                f"include_dbe={self.include_dbe}) but got {features.shape[-1]} in shape {features.shape}"
            )
        embedded = []
        # Formula components
        for i in range(self.formula_length):
            col = features[..., i:i+1]
            embedded.append(self.embed_formula_component(col, i, self._max_vals[i]))
        # DBE
        if self.include_dbe:
            dbe_col = features[..., self.formula_length:self.formula_length+1]
            embedded.append(self.embed_dbe_component(dbe_col, self._max_dbe))
        return torch.cat(embedded, dim=-1)

    def get_output_dim(self) -> int:
        raise NotImplementedError


class NoOpFeaturizer(BaseFeaturizer):
    """
    Returns raw (formula [+ DBE]) unchanged (cast to float), no expansion.
    Output dim = formula_length (+1 if include_dbe).
    """
    def __init__(self, formula_length, norm_vec_formula_elements, max_dbe_val, include_dbe: bool):
        super().__init__(formula_length, norm_vec_formula_elements, max_dbe_val, include_dbe)

    def embed_formula_component(self, x, component_idx, max_val):
        return x.float()
    def embed_dbe_component(self, x, max_val):
        return x.float()
    def get_output_dim(self) -> int:
        return self.formula_length + (1 if self.include_dbe else 0)


class OneHotFeaturizer(BaseFeaturizer):
    def embed_formula_component(self, x, component_idx, max_val):
        x_long = x.squeeze(-1).long().clamp(0, max_val)
        return F.one_hot(x_long, num_classes=max_val + 1).float()
    def embed_dbe_component(self, x, max_val: float):
        indices = (x.squeeze(-1) * 2).long()
        num_classes = int(max_val * 2) + 1
        indices = indices.clamp(0, num_classes - 1)
        return F.one_hot(indices, num_classes=num_classes).float()
    def get_output_dim(self) -> int:
        # Compute via dummy pass for robustness
        device = self.norm_vec_formula_elements.device
        dummy_formula = torch.zeros(1, 1, device=device)
        total = 0
        for i in range(self.formula_length):
            total += self.embed_formula_component(dummy_formula, i, self._max_vals[i]).shape[-1]
        if self.include_dbe:
            total += self.embed_dbe_component(dummy_formula, self._max_dbe).shape[-1]
        return total


class LearnedFeaturizer(BaseFeaturizer):
    def __init__(self,
                 formula_length,
                 norm_vec_formula_elements,
                 max_dbe_val,
                 include_dbe: bool,
                 component_embedding_dim: int):
        super().__init__(formula_length, norm_vec_formula_elements, max_dbe_val, include_dbe)
        self.component_embedding_dim = component_embedding_dim
        self.formula_embedders = nn.ModuleList()
        for i in range(formula_length):
            self.formula_embedders.append(nn.Embedding(self._max_vals[i] + 1, component_embedding_dim))
        if include_dbe:
            dbe_classes = int(self._max_dbe * 2) + 1
            self.dbe_embedder: Optional[nn.Embedding] = nn.Embedding(dbe_classes, component_embedding_dim)
        else:
            self.dbe_embedder: Optional[nn.Embedding] = None

    def embed_formula_component(self, x, component_idx, max_val):
        idx = x.squeeze(-1).long().clamp(0, max_val)
        return self.formula_embedders[component_idx](idx)
    def embed_dbe_component(self, x, max_val):
        if self.dbe_embedder is None:
            raise RuntimeError(
                f"DBE embedder is None but embed_dbe_component was called. "
                f"This happened because include_dbe=False was set during initialization "
                f"but a DBE component embedding was requested. "
                f"Either set include_dbe=True or remove DBE from the featurization."
            )
        indices = (x.squeeze(-1) * 2).long()
        num_classes = int(max_val * 2) + 1
        indices = indices.clamp(0, num_classes - 1)
        return self.dbe_embedder(indices)
    def get_output_dim(self) -> int:
        base = self.formula_length * self.component_embedding_dim
        return base + (self.component_embedding_dim if self.include_dbe else 0)


class _BaseFourierVariantFeaturizer(BaseFeaturizer):
    def __init__(self,
                 formula_length,
                 norm_vec_formula_elements,
                 max_dbe_val,
                 include_dbe: bool,
                 num_frequencies_per_component: int):
        super().__init__(formula_length, norm_vec_formula_elements, max_dbe_val, include_dbe)
        if num_frequencies_per_component <= 0:
            raise ValueError("num_frequencies_per_component must be positive")
        self.num_frequencies = num_frequencies_per_component
        self.register_buffer('freq_bands', (0.5 ** torch.arange(self.num_frequencies, dtype=torch.float32)) * (2 * np.pi), persistent=False)

    def _project(self, x: torch.Tensor):
        return x.float() * self.freq_bands.to(x.device)[None, :]

    def embed_formula_component(self, x, component_idx, max_val):
        return self._compute_specific(self._project(x))
    def embed_dbe_component(self, x, max_val):
        return self._compute_specific(self._project(x))
    def _compute_specific(self, args: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError
    def get_output_dim_factor(self) -> int:
        raise NotImplementedError
    def get_output_dim(self) -> int:
        comp_dim = self.num_frequencies * self.get_output_dim_factor()
        total = self.formula_length * comp_dim
        if self.include_dbe:
            total += comp_dim
        return total

class FourierConcatCosSinFeaturizer(_BaseFourierVariantFeaturizer):
    def _compute_specific(self, args): return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    def get_output_dim_factor(self): return 2

class FourierSinOnlyFeaturizer(_BaseFourierVariantFeaturizer):
    def _compute_specific(self, args): return torch.sin(args)
    def get_output_dim_factor(self): return 1

class FourierCosOnlyFeaturizer(_BaseFourierVariantFeaturizer):
    def _compute_specific(self, args): return torch.cos(args)
    def get_output_dim_factor(self): return 1

class FourierAbsSinFeaturizer(_BaseFourierVariantFeaturizer):
    def _compute_specific(self, args): return torch.abs(torch.sin(args))
    def get_output_dim_factor(self): return 1

class FourierPosCosFeaturizer(_BaseFourierVariantFeaturizer):
    def _compute_specific(self, args): return -torch.cos(args) + 1
    def get_output_dim_factor(self): return 1

class RBFFeaturizer(BaseFeaturizer):
    def __init__(self,
                 formula_length,
                 norm_vec_formula_elements,
                 max_dbe_val,
                 include_dbe: bool,
                 num_rbf_kernels: int):
        super().__init__(formula_length, norm_vec_formula_elements, max_dbe_val, include_dbe)
        if num_rbf_kernels <= 0:
            raise ValueError("num_rbf_kernels must be positive")
        self.num_kernels = num_rbf_kernels

    def _rbf(self, x: torch.Tensor, max_val: float):
        device = x.device
        centers = torch.linspace(0, max_val, self.num_kernels, device=device)
        width = max(max_val / self.num_kernels, 1e-6)
        diff = x.float() - centers[None, :]
        return torch.exp(-0.5 * (diff / width) ** 2) #type: ignore

    def embed_formula_component(self, x, component_idx, max_val):
        return self._rbf(x, float(max_val))
    def embed_dbe_component(self, x, max_val):
        return self._rbf(x, max_val)
    def get_output_dim(self) -> int:
        base = self.formula_length * self.num_kernels
        return base + (self.num_kernels if self.include_dbe else 0)


def _build_featurizer(
    featurizer_type: Literal[
        "onehot", "learned", "fourier", "rbf", "fourier-sines", "fourier-cos", "abs-sines", "pos-cos", "none"
    ],
    formula_length: int,
    norm_vec_formula_elements: torch.Tensor,
    max_dbe_val: torch.Tensor,
    include_dbe: bool,
    component_embedding_dim: int = 32,
    num_fourier_frequencies: int = 4,
    num_rbf_kernels: int = 16,
) -> BaseFeaturizer:
    """Shared implementation for the featurizer factories."""
    if norm_vec_formula_elements.shape[0] != formula_length:
        raise ValueError(
            f"norm_vec_formula_elements length mismatch: expected {formula_length}, "
            f"got {norm_vec_formula_elements.shape[0]}."
        )
    cls_map: dict[str, type[BaseFeaturizer]] = {
        "onehot": OneHotFeaturizer,
        "learned": LearnedFeaturizer,
        "fourier": FourierConcatCosSinFeaturizer,
        "rbf": RBFFeaturizer,
        "fourier-sines": FourierSinOnlyFeaturizer,
        "fourier-cos": FourierCosOnlyFeaturizer,
        "abs-sines": FourierAbsSinFeaturizer,
        "pos-cos": FourierPosCosFeaturizer,
        "none": NoOpFeaturizer,
    }
    if featurizer_type not in cls_map:
        raise ValueError(
            f"Unknown featurizer_type {featurizer_type!r}. "
            f"Available: {sorted(cls_map.keys())}."
        )

    cls = cls_map[featurizer_type]
    if cls is LearnedFeaturizer:
        if component_embedding_dim is None:
            raise ValueError(
                f"component_embedding_dim must be provided for LearnedFeaturizer, "
                f"but got None. Please specify a valid integer value."
            )
        return cls(formula_length, norm_vec_formula_elements, max_dbe_val, include_dbe, component_embedding_dim)
    if issubclass(cls, _BaseFourierVariantFeaturizer):
        return cls(
            formula_length,
            norm_vec_formula_elements,
            max_dbe_val,
            include_dbe,
            num_frequencies_per_component=num_fourier_frequencies,
        )
    if cls is RBFFeaturizer:
        if num_rbf_kernels is None:
            raise ValueError(
                f"num_rbf_kernels must be provided for RBFFeaturizer, "
                f"but got None. Please specify a valid integer value."
            )
        return cls(formula_length, norm_vec_formula_elements, max_dbe_val, include_dbe, num_rbf_kernels)
    # Runtime narrowing has excluded all special-cased subclasses; cast to Any so
    # pyrefly does not narrow the remaining union to Never.
    return cast(Any, cls)(formula_length, norm_vec_formula_elements, max_dbe_val, include_dbe)


def get_formula_featurizer(
    featurizer_type: Literal[
        "onehot", "learned", "fourier", "rbf", "fourier-sines", "fourier-cos", "abs-sines", "pos-cos", "none"
    ],
    formula_length: int,
    norm_vec_formula_elements: torch.Tensor,
    max_dbe_val: torch.Tensor,
    include_dbe: bool,
    component_embedding_dim: int = 32,
    num_fourier_frequencies: int = 4,
    num_rbf_kernels: int = 16,
) -> BaseFeaturizer:
    """
    Factory returning a featurizer over (formula [+ DBE]).

    Accepts both 2D node features (N, formula_length[+1]) and 3D token
    batches (B, L, formula_length[+1]).
    """
    return _build_featurizer(
        featurizer_type=featurizer_type,
        formula_length=formula_length,
        norm_vec_formula_elements=norm_vec_formula_elements,
        max_dbe_val=max_dbe_val,
        include_dbe=include_dbe,
        component_embedding_dim=component_embedding_dim,
        num_fourier_frequencies=num_fourier_frequencies,
        num_rbf_kernels=num_rbf_kernels,
    )


def get_graph_featurizer(
    featurizer_type: Literal[
        "onehot", "learned", "fourier", "rbf", "fourier-sines", "fourier-cos", "abs-sines", "pos-cos", "none"
    ],
    formula_length: int,
    norm_vec_formula_elements: torch.Tensor,
    max_dbe_val: torch.Tensor,
    include_dbe: bool,
    component_embedding_dim: int = 32,
    num_fourier_frequencies: int = 4,
    num_rbf_kernels: int = 16,
) -> BaseFeaturizer:
    """
    Deprecated alias for :func:`get_formula_featurizer`.

    Kept for backward compatibility with old graph-based call sites; new
    code should call :func:`get_formula_featurizer`.
    """
    return _build_featurizer(
        featurizer_type=featurizer_type,
        formula_length=formula_length,
        norm_vec_formula_elements=norm_vec_formula_elements,
        max_dbe_val=max_dbe_val,
        include_dbe=include_dbe,
        component_embedding_dim=component_embedding_dim,
        num_fourier_frequencies=num_fourier_frequencies,
        num_rbf_kernels=num_rbf_kernels,
    )

