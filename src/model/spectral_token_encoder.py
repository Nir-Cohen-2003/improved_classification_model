"""
Spectral token encoder.

Replaces the graph-based ``SpectralEncoder`` with a transformer operating on a
sequence-of-tokens representation. Inputs are :class:`~src.data.token_dataloader.TokenBatch`
dataclasses with packed variable-length sequences; output is one pooled vector
per spectrum.

The encoder uses PyTorch Flex Attention on a packed 1-D sequence so there is no
padding and no padded positions participate in attention.
"""

from __future__ import annotations

import copy
from typing import Any, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.nn.attention.flex_attention import create_block_mask, flex_attention


# --- Flex Attention compilation strategy (hybrid: Direction B+) ---
#
# PyTorch #158212: when flex_attention is compiled together with the q/k/v
# projections in a single Dynamo graph, the backward pass can corrupt
# v_proj/k_proj gradients.  We must isolate flex_attention into its own
# compilation graph.
#
# Previous approach: @torch.compiler.disable on the wrapper → graph break,
# but flex_attention ran FULLY EAGER (the public API's internal
# setup_compilation_env selects the "eager" backend, not Inductor).  The
# eager backend dispatches to sdpa_dense / sdpa_dense_backward, which
# materialise the full [1, H, T, T] scores matrix in fp32.  With T ≈ 34k
# (oversized molecule batch: 923 spectra × ~37 fragments), a single scores
# matrix is ~17.5 GiB and the backward keeps ~5 alive simultaneously → CUDA OOM.
#
# Current approach (hybrid): @torch.compiler.disable on the wrapper (proven
# graph break, in production since commit 2388ea6) + torch.compile(
# flex_attention, dynamic=True) called INSIDE the disabled region.  The
# @torch.compiler.disable guarantees the graph break that isolates
# flex_attention from the q/k/v projections (#158212 workaround).  The inner
# torch.compile starts its own independent Dynamo session and Inductor lowers
# the flex_attention HOP to a fused Triton kernel (flash-attention style,
# online softmax, O(T × BLOCK) memory).
#
# See reports/lib-flex-attention-oom.md (Direction B) for full rationale.
#
# Keep this lazy.  Inductor does not support per-head dimensions below 16, and
# creating a compiled callable before the model configuration is known made it
# possible for a failed compile probe to leave a callable that was invoked by a
# later eager fallback run.
MIN_COMPILED_FLEX_ATTENTION_HEAD_DIM = 16
_compiled_flex_attention: Optional[Any] = None


def _get_compiled_flex_attention() -> Any:
    """Create the compiled Flex Attention callable on first supported use."""
    global _compiled_flex_attention
    if _compiled_flex_attention is None:
        _compiled_flex_attention = torch.compile(flex_attention, dynamic=True)
    return _compiled_flex_attention

# Module-level graph-break decorator (proven mechanism for #158212 isolation).
# Reused by both _hybrid_flex_attention (primary) and _eager_flex_attention
# (fallback) — defined once here, NOT re-defined elsewhere.
if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    _flex_disable = torch.compiler.disable
else:
    _flex_disable = torch._dynamo.disable


@_flex_disable
def _hybrid_flex_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_mask: Any,
    kernel_options: dict,
) -> torch.Tensor:
    """Primary path (flex_attention_compile=True).

    Proven graph break (@_flex_disable isolates from q/k/v projections →
    #158212 workaround) + fused Triton kernel (inner torch.compile lowers
    flex_attention HOP via Inductor).  O(T × BLOCK) memory.
    """
    # Inductor's Flex Attention lowering requires both E and Ev >= 16.  Keep
    # this guard here as well as in the layer dispatch so direct callers cannot
    # trigger an unsupported compile accidentally.
    if (
        q.shape[-1] < MIN_COMPILED_FLEX_ATTENTION_HEAD_DIM
        or v.shape[-1] < MIN_COMPILED_FLEX_ATTENTION_HEAD_DIM
    ):
        return _eager_flex_attention(
            q, k, v, block_mask=block_mask, kernel_options=kernel_options
        )
    return _get_compiled_flex_attention()(
        q, k, v, block_mask=block_mask, kernel_options=kernel_options
    )


@_flex_disable
def _eager_flex_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    block_mask: Any,
    kernel_options: dict,
) -> torch.Tensor:
    """Fallback path (flex_attention_compile=False).

    Fully eager, unfused, O(T²) memory.  Debugging/rollback only — will OOM
    on large batches.  Also serves as the known-correct reference for the
    Phase 4 gradient fidelity test.
    """
    return flex_attention(q, k, v, block_mask=block_mask, kernel_options=kernel_options)

from ..configs import FinetuneModelConfig, PretrainEncoderConfig
from ..data.token_dataloader import TokenBatch
from .featurizers import get_formula_featurizer

# cls_cont is always reconstructed as 5-D by the Rust reader:
#   [precursor_mz, energy, ion_mode_P, ion_mode_N, has_energy]
# The encoder slices per use_collision_energy mode.
CLS_CONT_INDICES_ALWAYS         = [0, 1, 2, 3]        # 4-D: drop has_energy
CLS_CONT_INDICES_NEVER          = [0, 2, 3]           # 3-D: drop energy + has_energy
CLS_CONT_INDICES_WHEN_AVAILABLE = [0, 1, 2, 3, 4]    # 5-D: keep all

# Maximum positional-encoding length for the packed token sequence.
# 65536 = 1 + 65535, where 65535 is the largest unsigned 16-bit integer
# (the on-disk LMDB record stores the per-spectrum fragment count ``L``
# as ``uint16``, so the per-spectrum hard upper bound is 65535 fragments).
# The ``+ 1`` reserves a position slot for the CLS token, giving
# ``[CLS; fragment_0; ...; fragment_{L-1}]`` with ``L <= 65535``.
MAX_POSITIONS: int = 65536


class PositionalEncoding(nn.Module):
    """Positional encoding for packed token sequences."""

    def __init__(
        self,
        max_len: int,
        hidden_dim: int,
        encoding_type: Optional[str],
        encoding_dim: Optional[int] = None,
    ):
        super().__init__()
        self.encoding_type = encoding_type
        self.hidden_dim = hidden_dim

        if encoding_type is None or encoding_type == "none":
            self.pe = None
        elif encoding_type == "sinusoidal":
            pe_dim = encoding_dim if encoding_dim is not None else hidden_dim
            pe = self._build_sinusoidal_pe(max_len, pe_dim)
            self.register_buffer("_pe", pe, persistent=False)
            self.pe = nn.Linear(pe_dim, hidden_dim) if pe_dim != hidden_dim else None
        elif encoding_type == "learned":
            pe_dim = encoding_dim if encoding_dim is not None else hidden_dim
            self._embedding = nn.Embedding(max_len, pe_dim)
            self.pe = nn.Linear(pe_dim, hidden_dim) if pe_dim != hidden_dim else None
        else:
            raise ValueError(
                f"Unknown positional_encoding_type '{encoding_type}'. "
                f"Available: 'sinusoidal', 'learned', 'none'."
            )

    @staticmethod
    def _build_sinusoidal_pe(max_len: int, dim: int) -> torch.Tensor:
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32)
            * (-torch.log(torch.tensor(10000.0)) / dim)
        )
        pe = torch.zeros(max_len, dim, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        if dim > 1:
            pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, position_ids: torch.Tensor) -> torch.Tensor:
        """Return positional encodings for the given packed ``position_ids``."""
        if self.encoding_type is None or self.encoding_type == "none":
            return torch.zeros(position_ids.shape[0], self.hidden_dim, device=position_ids.device)

        if self.encoding_type == "sinusoidal":
            enc = self._pe[position_ids]
        else:  # learned
            enc = self._embedding(position_ids)

        if self.pe is not None:
            enc = self.pe(enc)
        return enc


class FlexTransformerEncoderLayer(nn.Module):
    """Transformer encoder layer using PyTorch Flex Attention."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        activation: Union[str, Any] = F.relu,
        layer_norm_eps: float = 1e-5,
        norm_first: bool = False,
        flex_attention_backend: str = "AUTO",
        flex_attention_compile: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.norm_first = norm_first
        self.flex_attention_backend = flex_attention_backend
        self.flex_attention_compile = flex_attention_compile

        if d_model % nhead != 0:
            raise ValueError(
                f"d_model ({d_model}) must be divisible by nhead ({nhead})."
            )

        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)

        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)

        self.norm1 = nn.LayerNorm(d_model, eps=layer_norm_eps)
        self.norm2 = nn.LayerNorm(d_model, eps=layer_norm_eps)

        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)

        if isinstance(activation, str):
            self.activation = getattr(F, activation)
        else:
            self.activation = activation

    def _sa_block(
        self,
        x: torch.Tensor,
        block_mask: Any,
    ) -> torch.Tensor:
        """Self-attention block using flex_attention."""
        T = x.shape[0]
        # Project and reshape to (1, nhead, T, head_dim)
        q = self.q_proj(x).view(T, self.nhead, self.head_dim).transpose(0, 1).unsqueeze(0)
        k = self.k_proj(x).view(T, self.nhead, self.head_dim).transpose(0, 1).unsqueeze(0)
        v = self.v_proj(x).view(T, self.nhead, self.head_dim).transpose(0, 1).unsqueeze(0)

        # Scale queries by 1/sqrt(head_dim) so attention logits stay in a
        # numerically stable range. Without this, large QK dot products can
        # saturate softmax and produce Inf/NaN gradients in the backward pass,
        # especially with bf16-mixed precision and high-dimensional targets.
        q = q / (self.head_dim ** 0.5)

        q, k, v = (t.contiguous() for t in (q, k, v))

        # ``flex_attention`` is configured with the backend chosen in the
        # architecture config (``AUTO`` by default). ``AUTO`` lets PyTorch
        # dispatch to a FlashAttention kernel when ``flash_attn`` is installed
        # and the mask pattern is supported, otherwise it falls back to the
        # Triton Flex kernel.
        kernel_options = {"BACKEND": self.flex_attention_backend}
        if (
            self.flex_attention_compile
            and self.head_dim >= MIN_COMPILED_FLEX_ATTENTION_HEAD_DIM
        ):
            # Primary: proven graph break (@_flex_disable) + fused Triton kernel
            # via Inductor.  O(T × BLOCK) memory.  See _hybrid_flex_attention.
            out = _hybrid_flex_attention(
                q, k, v, block_mask=block_mask, kernel_options=kernel_options
            )
        else:
            # Fallback: fully eager, unfused, O(T²) memory.  Debugging/rollback.
            out = _eager_flex_attention(
                q, k, v, block_mask=block_mask, kernel_options=kernel_options
            )
        # out: (1, nhead, T, head_dim)
        out = out.squeeze(0).transpose(0, 1).reshape(T, self.d_model)
        return self.dropout3(self.out_proj(out))

    def _ff_block(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear2(self.dropout2(self.activation(self.linear1(x))))

    def forward(
        self,
        x: torch.Tensor,
        block_mask: Any,
    ) -> torch.Tensor:
        if self.norm_first:
            x = x + self._sa_block(self.norm1(x), block_mask)
            x = x + self._ff_block(self.norm2(x))
        else:
            x = self.norm1(x + self._sa_block(x, block_mask))
            x = self.norm2(x + self._ff_block(x))
        return x


class FlexTransformerEncoder(nn.Module):
    """Stack of Flex Attention transformer encoder layers."""

    def __init__(self, encoder_layer: FlexTransformerEncoderLayer, num_layers: int):
        super().__init__()
        self.layers = nn.ModuleList(
            [copy.deepcopy(encoder_layer) for _ in range(num_layers)]
        ) if num_layers > 0 else nn.ModuleList()
        self.num_layers = num_layers

    def forward(self, x: torch.Tensor, block_mask: Any) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x, block_mask)
        return x


class SpectralTokenEncoder(nn.Module):
    """
    Transformer encoder over packed spectral token sequences.

    Forward input is a :class:`TokenBatch` with packed fields ``formula``,
    ``cont``, ``cls_cont``, ``offsets``, ``position_ids``, ``lengths``.
    Output shape is ``[B, hidden_dim]`` where ``B = len(TokenBatch)``.
    """

    def __init__(
        self,
        config: Union[PretrainEncoderConfig, FinetuneModelConfig],
        norm_vec_formula_elements: torch.Tensor,
        max_dbe_val: torch.Tensor,
        mask_logic: str,
        include_dbe: bool = False,
    ):
        # Fail before allocating any encoder modules when a checkpoint-owned
        # finetune config was not resolved by the canonical trainer path.
        if isinstance(config, FinetuneModelConfig):
            missing = [
                name for name, value in (
                    ("encoder_architecture", config.encoder_architecture),
                    ("mask_logic", config.mask_logic),
                    ("use_collision_energy", config.use_collision_energy),
                ) if value is None
            ]
            if missing:
                raise ValueError(
                    "SpectralTokenEncoder received an unresolved FinetuneModelConfig; "
                    f"missing={missing!r}, active_load_mode requires checkpoint resolution first."
                )
        super().__init__()
        self.mask_logic = mask_logic

        if isinstance(config, PretrainEncoderConfig):
            arch = config.architecture
        elif isinstance(config, FinetuneModelConfig):
            arch = config.encoder_architecture
        else:
            raise TypeError(
                f"Expected PretrainEncoderConfig or FinetuneModelConfig, got {type(config).__name__}"
            )

        if arch is None:
            raise ValueError(
                "SpectralTokenEncoder requires a resolved encoder architecture, got None."
            )
        self.formula_length = arch.formula_length
        self.hidden_dim = arch.hidden_dim
        self.depth = arch.depth
        self.heads = arch.heads
        self.dropout = arch.dropout
        self.pooling = arch.pooling
        self.flex_attention_backend = arch.flex_attention_backend
        self.flex_attention_compile = arch.flex_attention_compile
        self.cls_layer_concat = arch.cls_layer_concat
        self.cls_concat_include_input = arch.cls_concat_include_input
        self.use_collision_energy = config.use_collision_energy

        # JSON-loaded metadata may provide lists instead of tensors
        if not isinstance(norm_vec_formula_elements, torch.Tensor):
            norm_vec_formula_elements = torch.tensor(
                norm_vec_formula_elements, dtype=torch.float32
            )
        norm_vec_formula_elements = norm_vec_formula_elements[: self.formula_length].float()
        if not isinstance(max_dbe_val, torch.Tensor):
            max_dbe_val = torch.tensor(max_dbe_val, dtype=torch.float32)

        # Formula featurizer (shared for fragment and CLS tokens)
        self.formula_featurizer = get_formula_featurizer(
            featurizer_type=arch.formula_featurizer_type,
            formula_length=self.formula_length,
            norm_vec_formula_elements=norm_vec_formula_elements,
            max_dbe_val=max_dbe_val,
            include_dbe=include_dbe,
        )
        formula_feat_dim = self.formula_featurizer.get_output_dim()

        # Continuous feature projections
        self.cont_proj = nn.Linear(3, self.hidden_dim)
        _CLS_SLICE_FOR_MODE = {
            "always":         CLS_CONT_INDICES_ALWAYS,
            "never":          CLS_CONT_INDICES_NEVER,
            "when_available": CLS_CONT_INDICES_WHEN_AVAILABLE,
        }
        self._cls_cont_slice = _CLS_SLICE_FOR_MODE[self.use_collision_energy]
        self.cls_cont_proj = nn.Linear(len(self._cls_cont_slice), self.hidden_dim)

        # Token projection: concat formula features + continuous features -> hidden_dim
        self.frag_proj = nn.Linear(formula_feat_dim + self.hidden_dim, self.hidden_dim)
        self.cls_proj = nn.Linear(formula_feat_dim + self.hidden_dim, self.hidden_dim)

        # Positional encoding for the full packed sequence [CLS; fragments].
        # ``max_len`` is set to ``MAX_POSITIONS`` (see the module-level
        # constant for the exact derivation) so the encoder can attend to
        # any spectrum with up to the uint16-maximum fragment count.
        self.positional_encoding = PositionalEncoding(
            max_len=MAX_POSITIONS,
            hidden_dim=self.hidden_dim,
            encoding_type=arch.positional_encoding_type,
            encoding_dim=arch.positional_encoding_dim,
        )

        # Input LayerNorm before the transformer stack normalises the combined
        # token + positional embeddings so the first self-attention layer sees
        # unit-variance inputs.  This works in tandem with pre-LayerNorm inside
        # each FlexTransformerEncoderLayer (norm_first=True) to keep activations
        # well-conditioned throughout the forward pass.
        self.input_norm = nn.LayerNorm(self.hidden_dim)

        # Transformer encoder using Flex Attention
        encoder_layer = FlexTransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.heads,
            dim_feedforward=self.hidden_dim * 4,
            dropout=self.dropout,
            activation=F.relu,
            norm_first=True,
            flex_attention_backend=self.flex_attention_backend,
            flex_attention_compile=self.flex_attention_compile,
        )
        self.transformer = FlexTransformerEncoder(encoder_layer, num_layers=self.depth)

        # Output dimension: when cls_layer_concat is enabled, the pooled vector
        # is the concatenation of CLS tokens from multiple transformer layers
        # (and optionally the pre-transformer input), so output_dim grows
        # proportionally.  Otherwise it is just hidden_dim.
        if self.cls_layer_concat:
            num_concat = self.depth + (1 if self.cls_concat_include_input else 0)
            self.output_dim = self.hidden_dim * num_concat
        else:
            self.output_dim = self.hidden_dim

        # Initialise all parameters for numerical stability at start of training.
        self._init_weights()

    def _init_weights(self) -> None:
        """Careful weight initialisation for the encoder's Linear layers.

        Output projections (``out_proj``, ``linear2``) are zero-initialised so
        every transformer residual branch starts as the identity, preventing
        activation spikes in early training steps.  All other Linear layers use
        a small Xavier uniform init with gain 0.8.  Non-Linear parameters
        (LayerNorm gains/biases, embeddings, formula featurizer internals) are
        left at their default initialisation.
        """
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if "out_proj" in name or "linear2" in name:
                    nn.init.zeros_(module.weight)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)
                else:
                    nn.init.xavier_uniform_(module.weight, gain=0.8)
                    if module.bias is not None:
                        nn.init.zeros_(module.bias)

    def _build_block_mask(
        self,
        formula: torch.Tensor,
        offsets: torch.Tensor,
        position_ids: torch.Tensor,
    ) -> Any:
        """Build a Flex Attention BlockMask for the packed sequence."""
        T = formula.shape[0]
        device = formula.device
        B = int(offsets.shape[0]) - 1

        # document_id[i] = sample index for token i.
        lengths_with_cls = offsets[1:] - offsets[:-1]
        document_id = torch.repeat_interleave(
            torch.arange(B, device=device, dtype=torch.int64),
            lengths_with_cls.long(),
        )

        # Pre-split formula into per-dimension 1-D tensors (captured by the closure).
        # Each is a column view of `formula` (shape [T]); indexing with a scalar
        # tensor yields a 0-dim scalar — a purely pointwise gather, which is the
        # only kind of op allowed inside flex_attention's pointwise mask subgraph.
        formula_dims = [formula[:, d] for d in range(formula.shape[1])]
        n_dims = len(formula_dims)  # Python int (= F=7 from config); static at trace time

        def mask_mod(b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor) -> torch.Tensor:
            same_doc = document_id[q_idx] == document_id[kv_idx]

            # CLS attends to all tokens in its sample; all tokens attend to CLS.
            q_is_cls = position_ids[q_idx] == 0
            kv_is_cls = position_ids[kv_idx] == 0
            cls_allowed = q_is_cls | kv_is_cls

            # Fragment-fragment pairwise rule using raw formula counts.
            # Original: ((f_q >= f_kv).all() | (f_kv >= f_q).all())  — .all() is a
            # reduction and cannot be lowered in flex_attention's pointwise mask
            # subgraph (PyTorch #141627). Decompose the AND-over-dims into a loop
            # of scalar comparisons so every op stays pointwise. `n_dims` is a
            # Python int, so Dynamo unrolls this loop at trace time.
            all_q_dominates = True   # Python bool seed; True & tensor -> tensor (pointwise)
            all_kv_dominates = True
            for d in range(n_dims):
                f_q_d = formula_dims[d][q_idx]      # 0-dim scalar tensor
                f_kv_d = formula_dims[d][kv_idx]    # 0-dim scalar tensor
                all_q_dominates = all_q_dominates & (f_q_d >= f_kv_d)
                all_kv_dominates = all_kv_dominates & (f_kv_d >= f_q_d)
            pairwise = all_q_dominates | all_kv_dominates

            return same_doc & (cls_allowed | pairwise)

        return create_block_mask(
            mask_mod,
            B=1,
            H=None,
            Q_LEN=T,
            KV_LEN=T,
            device=device,
            _compile=True,
        )

    @staticmethod
    def _check_finite(
        tensor: torch.Tensor, label: str, batch_idx: int = -1
    ) -> None:
        """Assert all entries are finite; raise verbose RuntimeError otherwise."""
        if torch.compiler.is_compiling():
            return  # skip debug checks inside torch.compile; they read back tensor values which is unsafe inside CUDAGraph regions
        if not torch.isfinite(tensor).all():
            nan_cnt = int(torch.isnan(tensor).sum().item())
            inf_cnt = int(torch.isinf(tensor).sum().item())
            finite_vals = tensor[torch.isfinite(tensor)]
            finite_range = (
                f"[{finite_vals.min().item():.6e}, {finite_vals.max().item():.6e}]"
                if finite_vals.numel() > 0
                else "[]"
            )
            raise RuntimeError(
                f"Non-finite tensor in SpectralTokenEncoder.forward: {label}. "
                f"shape={list(tensor.shape)}, "
                f"NaN count={nan_cnt}, Inf count={inf_cnt}, "
                f"finite_range={finite_range}"
            )

    def forward(self, batch: TokenBatch) -> torch.Tensor:
        formula = batch.formula           # [T, F]
        cont = batch.cont                 # [T - B, 3]
        cls_cont = batch.cls_cont         # [B, 5]  (reader always returns 5-D)
        offsets = batch.offsets           # [B + 1]
        position_ids = batch.position_ids # [T]
        lengths = batch.lengths           # [B]

        T = formula.shape[0]
        B = int(offsets.shape[0]) - 1
        device = formula.device

        # Embed raw formulas for all tokens (CLS + fragments) in one call.
        formula_emb = self.formula_featurizer(formula)  # [T, formula_feat_dim]
        self._check_finite(formula_emb, "formula_emb (after formula_featurizer)")

        # Fragment-only continuous features.
        frag_cont_emb = self.cont_proj(cont)  # [T - B, hidden_dim]
        self._check_finite(frag_cont_emb, "frag_cont_emb (after cont_proj)")
        frag_formula_emb = formula_emb[position_ids > 0]  # [T - B, formula_feat_dim]
        frag_emb = self.frag_proj(torch.cat([frag_formula_emb, frag_cont_emb], dim=-1))
        self._check_finite(frag_emb, "frag_emb (after frag_proj)")

        # CLS continuous features.
        cls_indices = offsets[:-1]  # [B]
        cls_formula_emb = formula_emb[cls_indices]  # [B, formula_feat_dim]
        max_cls_idx = max(self._cls_cont_slice)
        if cls_cont.shape[-1] <= max_cls_idx:
            # Old LMDBs may have 4-D cls_cont (missing has_energy at index 4).
            # If use_collision_energy='when_available', pad with has_energy=0
            # for backward compatibility instead of crashing.
            if (
                self.use_collision_energy == "when_available"
                and cls_cont.shape[-1] == 4
                and max_cls_idx == 4
            ):
                import warnings
                warnings.warn(
                    f"cls_cont has only 4 columns but use_collision_energy="
                    f"'when_available' expects 5 (missing has_energy flag). "
                    f"Padding with has_energy=0 for backward compatibility. "
                    f"Consider rebuilding the LMDB with the latest pipeline.",
                    UserWarning,
                )
                padding = torch.zeros(
                    cls_cont.shape[0], 1,
                    dtype=cls_cont.dtype, device=cls_cont.device,
                )
                cls_cont = torch.cat([cls_cont, padding], dim=-1)
            else:
                raise ValueError(
                    f"cls_cont has {cls_cont.shape[-1]} columns, but the encoder "
                    f"expects at least {max_cls_idx + 1} "
                    f"(cls_cont_slice={self._cls_cont_slice}, "
                    f"use_collision_energy={self.use_collision_energy!r}). "
                    f"The data may have been generated with a different "
                    f"token_feature_spec."
                )
        cls_cont = cls_cont[:, self._cls_cont_slice]
        assert cls_cont.shape[-1] == self.cls_cont_proj.in_features, (
            f"cls_cont dim {cls_cont.shape[-1]} != cls_cont_proj input "
            f"{self.cls_cont_proj.in_features} (use_collision_energy="
            f"{self.use_collision_energy!r})"
        )
        cls_cont_emb = self.cls_cont_proj(cls_cont)  # [B, hidden_dim]
        self._check_finite(cls_cont_emb, "cls_cont_emb (after cls_cont_proj)")
        cls_emb = self.cls_proj(torch.cat([cls_formula_emb, cls_cont_emb], dim=-1))
        self._check_finite(cls_emb, "cls_emb (after cls_proj)")

        # Pack CLS and fragment embeddings into a single sequence.
        x = torch.empty(T, self.hidden_dim, device=device, dtype=frag_emb.dtype)
        x[cls_indices] = cls_emb
        fragment_positions = (position_ids > 0).nonzero(as_tuple=True)[0]
        x[fragment_positions] = frag_emb

        # Add positional encoding.
        pe = self.positional_encoding(position_ids).to(x.device)
        if pe.numel() > 0:
            x = x + pe
        self._check_finite(x, "x (after positional encoding)")

        # Input LayerNorm: normalise the combined token + positional encoding
        # before the first transformer layer.  This is separate from the per-layer
        # pre-LayerNorm inside FlexTransformerEncoderLayer and provides a clean
        # initial conditioning for the entire residual stream.
        x = self.input_norm(x)
        self._check_finite(x, "x (after input_norm)")

        # Build block mask once and reuse across all transformer layers.
        if self.mask_logic == "none":
            lengths_with_cls = offsets[1:] - offsets[:-1]
            document_id = torch.repeat_interleave(
                torch.arange(B, device=device, dtype=torch.int64),
                lengths_with_cls.long(),
            )

            def mask_mod(
                b: torch.Tensor,
                h: torch.Tensor,
                q_idx: torch.Tensor,
                kv_idx: torch.Tensor,
            ) -> torch.Tensor:
                return document_id[q_idx] == document_id[kv_idx]

            block_mask = create_block_mask(
                mask_mod,
                B=1,
                H=None,
                Q_LEN=T,
                KV_LEN=T,
                device=device,
                _compile=True,
            )
        else:
            block_mask = self._build_block_mask(formula, offsets, position_ids)

        # Pooling: the CLS token represents the whole spectrum.
        if self.pooling != "cls":
            raise ValueError(
                f"SpectralTokenEncoder only supports 'cls' pooling, got {self.pooling!r}."
            )

        if self.cls_layer_concat:
            # Run transformer layers one-by-one and collect the CLS token
            # from each layer's output (and optionally the pre-transformer
            # input).  The concatenated vector has dimension
            # ``hidden_dim * num_concat`` (see ``self.output_dim``).
            cls_outputs: list[torch.Tensor] = []
            if self.cls_concat_include_input:
                cls_outputs.append(x[cls_indices])
            for i, layer in enumerate(self.transformer.layers):
                x = layer(x, block_mask)
                self._check_finite(x, f"x after transformer layer {i}")
                cls_outputs.append(x[cls_indices])
            return torch.cat(cls_outputs, dim=-1)
        else:
            # Standard path: run all layers, return final CLS.
            x = self.transformer(x, block_mask)  # [T, hidden_dim]
            self._check_finite(x, "x (after all transformer layers)")
            return x[cls_indices]
