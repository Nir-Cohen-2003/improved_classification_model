"""
Token-based classifier for Stage 3 fine-tuning.

This is the token analogue of ``SimpleGNNClassifier``: it wraps a
:class:`SpectralTokenEncoder`, an optional pretraining head, and a classifier
backend, consuming :class:`~src.data.token_dataloader.TokenBatch` inputs.
"""

from typing import List, Optional


_VALID_EMBEDDING_SOURCES = ("encoder", "head", "last_hidden_layer")

import torch
import torch.nn as nn

from ..configs import FinetuneModelConfig, MLPHeadConfig
from ..data.mol_annotation import EMBEDDING_DIMS
from .mlp_heads import create_mlp_head
from .spectral_token_encoder import (
    CLS_CONT_INDICES_ALWAYS,
    CLS_CONT_INDICES_NEVER,
    CLS_CONT_INDICES_WHEN_AVAILABLE,
    SpectralTokenEncoder,
)
from .featurizers import get_formula_featurizer
from ..training.embedding_ablation import pool_and_mix_torch


class FormulaClsMLPEncoder(nn.Module):
    """Fresh CLS-only formula and acquisition-metadata encoder.

    This intentionally never reads fragment formulae, fragment continuous
    features, positions, lengths, or attention masks.  ``batch.offsets[:-1]``
    identifies the precursor formula row for each packed spectrum, and
    ``batch.cls_cont`` carries the five CLS metadata values.
    """

    def __init__(
        self,
        config: FinetuneModelConfig,
        norm_vec_formula_elements: torch.Tensor,
        max_dbe_val: torch.Tensor,
        mask_logic: str,
    ):
        super().__init__()
        if config.encoder_architecture is None:
            raise ValueError(
                "FormulaClsMLPEncoder requires encoder_architecture; "
                f"got {config.encoder_architecture!r}."
            )
        if config.use_collision_energy is None:
            raise ValueError(
                "FormulaClsMLPEncoder requires use_collision_energy to be resolved; "
                f"got {config.use_collision_energy!r}."
            )
        arch = config.encoder_architecture
        self.mask_logic = mask_logic
        self.formula_length = arch.formula_length
        self.hidden_dim = arch.hidden_dim
        self.use_collision_energy = config.use_collision_energy
        self.formula_featurizer = get_formula_featurizer(
            featurizer_type=arch.formula_featurizer_type,
            formula_length=arch.formula_length,
            norm_vec_formula_elements=torch.as_tensor(norm_vec_formula_elements).float()[: arch.formula_length],
            max_dbe_val=torch.as_tensor(max_dbe_val).float(),
            include_dbe=False,
        )
        formula_dim = self.formula_featurizer.get_output_dim()
        self.formula_proj = nn.Linear(formula_dim, self.hidden_dim)
        slices = {
            "always": CLS_CONT_INDICES_ALWAYS,
            "never": CLS_CONT_INDICES_NEVER,
            "when_available": CLS_CONT_INDICES_WHEN_AVAILABLE,
        }
        self._cls_cont_slice = slices[self.use_collision_energy]
        self.cls_cont_proj = nn.Linear(len(self._cls_cont_slice), self.hidden_dim)
        self.cls_proj = nn.Linear(self.hidden_dim * 2, self.hidden_dim)
        self.output_dim = self.hidden_dim

    def forward(self, batch) -> torch.Tensor:
        cls_indices = batch.offsets[:-1]
        cls_formula = batch.formula[cls_indices]
        cls_formula_emb = self.formula_proj(self.formula_featurizer(cls_formula))

        cls_cont = batch.cls_cont
        if cls_cont.shape[-1] != 5:
            raise ValueError(
                "FormulaClsMLPEncoder requires TokenBatch.cls_cont to have exactly "
                "5 columns before collision-energy mode slicing: "
                f"got shape={tuple(cls_cont.shape)}, columns={cls_cont.shape[-1]}, "
                f"expected_columns=5, use_collision_energy={self.use_collision_energy!r}, "
                f"cls_cont_slice={self._cls_cont_slice}."
            )
        cls_cont_emb = self.cls_cont_proj(cls_cont[:, self._cls_cont_slice])
        return self.cls_proj(torch.cat([cls_formula_emb, cls_cont_emb], dim=-1))


class SimpleTokenClassifier(nn.Module):
    """Token/CLS encoder + optional pretraining head + classifier backend.

    Mirrors the architecture modes of ``SimpleGNNClassifier``:

    1. **Encoder → MLP** (default):
       ``TokenBatch → encoder → classifier_mlp → logits``
    2. **Encoder → Pretraining Head → MLP**:
       ``TokenBatch → encoder → pretraining_head → classifier_mlp → logits``
    3. **Encoder → (Pretraining Head) → Extract embeddings**:
       For non-MLP backends, ``forward()`` returns the embedding vector.

    Args:
        config: Fine-tune model configuration.
        norm_vec_formula_elements: Normalisation vector for formula elements.
        max_dbe_val: Maximum DBE value.
        num_classes: Number of output classes.
        mask_logic: Attention mask logic name.
        pretraining_head: Optional pretraining head (e.g. fingerprint_head
            from ``SpectralTokenRegressor``). When provided and
            ``config.classifier.embedding_source == "head"``, the classifier
            receives the pretraining head's output instead of the encoder's
            pooled output.
        classifier_backend: Optional pre-built classifier backend. If ``None``
            and ``config.classifier.classifier_type == "mlp"``, an MLP head
            is created automatically from ``config.classifier.mlp_head``.
    """

    def __init__(
        self,
        config: FinetuneModelConfig,
        norm_vec_formula_elements: torch.Tensor,
        max_dbe_val: torch.Tensor,
        num_classes: int,
        mask_logic: str = "formula_dominance",
        pretraining_head: Optional[nn.Module] = None,
        classifier_backend: Optional[nn.Module] = None,
        embedding_target_dim: Optional[int] = None,
    ):
        super().__init__()
        self.config = config
        if config.model_kind == "formula_cls_mlp" and pretraining_head is not None:
            raise ValueError(
                "model_kind='formula_cls_mlp' cannot receive a pretraining_head; "
                f"got pretraining_head={type(pretraining_head).__name__!r}."
            )
        if config.model_kind == "formula_cls_mlp" and embedding_target_dim is not None:
            raise ValueError(
                "model_kind='formula_cls_mlp' cannot construct an embedding head; "
                f"got embedding_target_dim={embedding_target_dim!r}."
            )
        if config.model_kind == "formula_cls_mlp":
            self.encoder = FormulaClsMLPEncoder(
                config,
                norm_vec_formula_elements,
                max_dbe_val,
                mask_logic=mask_logic,
            )
        else:
            self.encoder = SpectralTokenEncoder(
                config,
                norm_vec_formula_elements,
                max_dbe_val,
                mask_logic=mask_logic,
            )

        # Optional pretraining head (e.g. fingerprint predictor from Stage 1)
        self.pretraining_head = pretraining_head
        self._validate_injected_embedding_provenance()
        if config.classifier.ablation_ground_truth_embedding_fraction is not None:
            provenance = {
                "target_kind": getattr(pretraining_head, "target_kind", None),
                "target_name": getattr(pretraining_head, "target_name", None),
                "single_target": getattr(pretraining_head, "single_target", None),
                "output_dim": getattr(pretraining_head, "output_dim", None),
            }
            from ..training.embedding_ablation import validate_fidelity_head_provenance
            try:
                validate_fidelity_head_provenance(provenance)
            except ValueError as exc:
                raise ValueError(f"Invalid injected embedding-fidelity head provenance: {exc}") from exc

        # Determine classifier input dimension.  Validate the configured source
        # here, while also keeping the same contract available to explicit
        # extraction overrides used by ensemble feature generation.
        self._classifier_input_dim = self.embedding_dim_for_source(
            self.config.classifier.embedding_source
        )
        fraction = self.config.classifier.ablation_ground_truth_embedding_fraction
        if fraction is not None and self._classifier_input_dim != 384:
            raise ValueError(
                "Embedding-fidelity requires a runtime 384-D pretraining head output; "
                f"resolved embedding_source={self.config.classifier.embedding_source!r}, "
                f"head_dimension={self._classifier_input_dim!r}."
            )

        # Classifier backend
        if classifier_backend is not None:
            self.classifier = classifier_backend
        elif config.classifier.classifier_type == "mlp":
            mlp_cfg = config.classifier.mlp_head
            # Backward compatibility: if classifier config is default,
            # fall back to the legacy ``head`` field.
            if (
                mlp_cfg.hidden_layers_sizes == MLPHeadConfig().hidden_layers_sizes
                and mlp_cfg.use_layer_norm == MLPHeadConfig().use_layer_norm
                and mlp_cfg.dropout == MLPHeadConfig().dropout
            ):
                mlp_cfg = config.head
            self.classifier = create_mlp_head(
                input_dim=self._classifier_input_dim,
                output_dim=num_classes,
                hidden_layers_sizes=mlp_cfg.hidden_layers_sizes,
                dropout_rate=mlp_cfg.dropout,
                use_layer_norm=mlp_cfg.use_layer_norm,
            )
        else:
            # Non-MLP backends are not nn.Modules; they live outside the model
            # and are applied after embedding extraction.
            self.classifier = None

        self.embedding_head = None
        if embedding_target_dim is not None:
            if config.embedding_head is None:
                raise ValueError(
                    "embedding_target_dim was provided, but model_config.embedding_head "
                    "is missing. Joint finetuning requires an explicit embedding_head."
                )
            if config.classifier.classifier_type != "mlp":
                raise ValueError(
                    "Joint finetuning requires classifier_type='mlp'; non-MLP backends "
                    f"cannot optimize embedding_head (got {config.classifier.classifier_type!r})."
                )
            head_cfg = config.embedding_head
            self.embedding_head = create_mlp_head(
                input_dim=self._classifier_input_dim,
                output_dim=embedding_target_dim,
                hidden_layers_sizes=head_cfg.hidden_layers_sizes,
                dropout_rate=head_cfg.dropout,
                use_layer_norm=head_cfg.use_layer_norm,
            )
            self.embedding_target_dim = int(embedding_target_dim)
        else:
            self.embedding_target_dim = None

    def forward(self, batch):
        """Forward pass.

        Returns encoder embeddings when a non-MLP backend is configured,
        otherwise returns classifier logits.
        """
        x = self.encoder(batch)

        if self.pretraining_head is not None:
            if self.config.classifier.embedding_source == "head":
                x = self.pretraining_head(x)
            elif self.config.classifier.embedding_source == "last_hidden_layer":
                x = self.pretraining_head.get_last_hidden_layer(x)

        if self.classifier is not None:
            strat = self.config.classifier.pooling_strategy
            fraction = self.config.classifier.ablation_ground_truth_embedding_fraction
            if fraction is not None:
                if strat != "mean":
                    raise ValueError(
                        "Embedding-fidelity MLP requires pooling_strategy='mean'; "
                        f"got {strat!r}."
                    )
                if batch.mol_label is None:
                    raise ValueError(
                        "Embedding-fidelity MLP requires batch.mol_label for molecule pooling; "
                        f"batch_size={len(batch)}, fraction={fraction!r}."
                    )
                if batch.multi_y is None or "chemberta-v3" not in batch.multi_y:
                    raise ValueError(
                        "Embedding-fidelity MLP requires batch.multi_y['chemberta-v3']; "
                        f"available_targets={sorted(batch.multi_y or {})!r}, batch_size={len(batch)}."
                    )
                x = pool_and_mix_torch(x, batch.multi_y["chemberta-v3"], batch.mol_label, fraction)
            elif strat is not None:
                assert batch.mol_label is not None, (
                    "pooling_strategy is set but batch.mol_label is None. "
                    "Ensure require_mol_label=True and MoleculeGroupingBatchSampler "
                    "are enabled when pooling_strategy is not None."
                )
                from src.model.pooling import pool_embeddings_torch
                x = pool_embeddings_torch(x, batch.mol_label, strat)  # [M, d]
            class_logits = self.classifier(x)
            if self.embedding_head is not None:
                return {"class_logits": class_logits, "embedding_pred": self.embedding_head(x)}
            return class_logits   # [M, num_classes] when pooling, [B, num_classes] otherwise

        # For non-MLP backends, return the embedding vector
        return x

    def _validate_injected_embedding_provenance(self) -> None:
        """Validate embedding-head provenance even when the configured source is encoder."""
        if self.pretraining_head is None:
            return
        target_kind = getattr(self.pretraining_head, "target_kind", None)
        if target_kind != "EMBEDDING":
            return
        single_target = getattr(self.pretraining_head, "single_target", None)
        if single_target is not True:
            raise ValueError(
                "Head-derived embeddings require attested single-target "
                "fingerprint or known embedding provenance; discovered "
                f"target_kind={target_kind!r}, single_target={single_target!r}."
            )
        target_name = getattr(self.pretraining_head, "target_name", None)
        expected_dim = EMBEDDING_DIMS.get(target_name) if isinstance(target_name, str) else None
        if expected_dim is None:
            raise ValueError(
                "Embedding representation-head provenance must name a known "
                f"embedding target; got target_name={target_name!r}. "
                f"Known targets={sorted(EMBEDDING_DIMS)!r}."
            )
        output_dim = getattr(self.pretraining_head, "output_dim", None)
        if output_dim != expected_dim:
            raise ValueError(
                "Embedding representation-head output_dim does not match its "
                f"attested target: target_name={target_name!r}, "
                f"expected_dim={expected_dim}, got output_dim={output_dim!r}."
            )

    def _validate_embedding_source(self, embedding_source: str) -> str:
        """Validate and resolve a configured or explicitly overridden source."""
        if embedding_source not in _VALID_EMBEDDING_SOURCES:
            raise ValueError(
                f"Unknown embedding_source={embedding_source!r}; "
                f"expected one of {_VALID_EMBEDDING_SOURCES!r}."
            )
        if embedding_source in ("head", "last_hidden_layer"):
            if self.pretraining_head is None:
                raise ValueError(
                    f"embedding_source={embedding_source!r} requires an attested "
                    "pretraining_head, but got None."
                )
            target_kind = getattr(self.pretraining_head, "target_kind", None)
            single_target = getattr(self.pretraining_head, "single_target", None)
            if target_kind not in {"FINGERPRINT", "EMBEDDING"} or single_target is not True:
                raise ValueError(
                    "Head-derived embeddings require attested single-target "
                    "fingerprint or known embedding provenance; discovered "
                    f"target_kind={target_kind!r}, single_target={single_target!r}."
                )
            self._validate_injected_embedding_provenance()
        return embedding_source

    def embedding_dim_for_source(self, embedding_source: str) -> int:
        """Return the output dimension for a configured extraction source."""
        source = self._validate_embedding_source(embedding_source)
        if source == "encoder":
            return self.encoder.output_dim
        if source == "head":
            return self.pretraining_head.output_dim
        return self.pretraining_head.last_hidden_layer_dim

    def get_embedding(self, batch, embedding_source: Optional[str] = None) -> torch.Tensor:
        """Extract an embedding, optionally overriding the configured source.

        ``None`` preserves the classifier configuration.  An explicit source
        is validated independently so callers cannot accidentally request a
        head-derived representation without a valid single-target representation
        head contract.
        """
        source = self.config.classifier.embedding_source if embedding_source is None else embedding_source
        self._validate_embedding_source(source)
        x = self.encoder(batch)
        if source == "head":
            x = self.pretraining_head(x)
        elif source == "last_hidden_layer":
            x = self.pretraining_head.get_last_hidden_layer(x)
        return x

    @property
    def classifier_input_dim(self) -> int:
        """Dimensionality of the vector fed into the classifier backend."""
        return self._classifier_input_dim
