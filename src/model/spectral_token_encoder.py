"""
Spectral token encoder.

Replaces the graph-based ``SpectralEncoder`` with a transformer operating on
sequence-of-tokens representation. Inputs are :class:`~src.data.token_dataloader.TokenBatch`
dataclasses; output is one pooled vector per spectrum.
"""

from __future__ import annotations

from typing import Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..configs import FinetuneModelConfig, PretrainEncoderConfig
from ..data.token_building.mask_builders import get_mask_builder
from ..data.token_dataloader import TokenBatch
from .featurizers import get_formula_featurizer


class PositionalEncoding(nn.Module):
    """Optional positional encoding for the transformer token sequence."""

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

    def forward(self, seq_len: int) -> torch.Tensor:
        if self.encoding_type is None or self.encoding_type == "none":
            return torch.zeros(1, 1)

        if self.encoding_type == "sinusoidal":
            enc = self._pe[:seq_len]
        else:  # learned
            enc = self._embedding(torch.arange(seq_len, device=self._embedding.weight.device))

        if self.pe is not None:
            enc = self.pe(enc)
        return enc


class SpectralTokenEncoder(nn.Module):
    """
    Transformer encoder over spectral token sequences.

    Forward input is a :class:`TokenBatch` with fields ``formula``,
    ``cont``, ``cls_formula``, ``cls_cont``, ``padding_mask``.
    Output shape is ``[B, hidden_dim]`` where ``B = len(TokenBatch)``.
    """

    def __init__(
        self,
        config: Union[PretrainEncoderConfig, FinetuneModelConfig],
        norm_vec_formula_elements: torch.Tensor,
        max_dbe_val: torch.Tensor,
        max_peaks: int,
        mask_logic: str,
        include_dbe: bool = False,
    ):
        super().__init__()
        self.max_peaks = max_peaks
        self.mask_logic = mask_logic
        self.seq_len = 1 + max_peaks

        if isinstance(config, PretrainEncoderConfig):
            arch = config.architecture
        elif isinstance(config, FinetuneModelConfig):
            arch = config.encoder_architecture
        else:
            raise TypeError(
                f"Expected PretrainEncoderConfig or FinetuneModelConfig, got {type(config).__name__}"
            )

        self.formula_length = arch.formula_length
        self.hidden_dim = arch.hidden_dim
        self.depth = arch.depth
        self.heads = arch.heads
        self.dropout = arch.dropout
        self.pooling = arch.pooling

        if self.hidden_dim % self.heads != 0:
            raise ValueError(
                f"hidden_dim ({self.hidden_dim}) must be divisible by heads ({self.heads}) "
                f"for nn.MultiheadAttention."
            )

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
        self.cls_cont_proj = nn.Linear(4, self.hidden_dim)

        # Token projection: concat formula features + continuous features -> hidden_dim
        self.frag_proj = nn.Linear(formula_feat_dim + self.hidden_dim, self.hidden_dim)
        self.cls_proj = nn.Linear(formula_feat_dim + self.hidden_dim, self.hidden_dim)

        # Positional encoding for the full sequence [CLS; fragments]
        self.positional_encoding = PositionalEncoding(
            max_len=self.seq_len,
            hidden_dim=self.hidden_dim,
            encoding_type=arch.positional_encoding_type,
            encoding_dim=arch.positional_encoding_dim,
        )

        # Transformer encoder (standard, compile-friendly)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self.hidden_dim,
            nhead=self.heads,
            dim_feedforward=self.hidden_dim * 4,
            dropout=self.dropout,
            batch_first=True,
            norm_first=False,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=self.depth)

        # Mask builder callable
        self.mask_builder = get_mask_builder(mask_logic)

        self.output_dim = self.hidden_dim

    def _build_attention_mask(
        self,
        formula: torch.Tensor,
        padding_mask: torch.Tensor,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor]:
        """
        Build attention mask and key-padding mask for ``nn.TransformerEncoder``.

        Args:
            formula: ``[B, max_peaks, F]`` fragment formula counts.
            padding_mask: ``[B, max_peaks]`` bool, ``True`` = valid fragment.

        Returns:
            ``(attn_mask, key_padding_mask)`` where ``attn_mask`` has shape
            ``[B * heads, seq_len, seq_len]`` (``True`` = masked out) or ``None``,
            and ``key_padding_mask`` has shape ``[B, seq_len]`` (``True`` = masked out).
        """
        B, L, _ = formula.shape
        device = formula.device
        seq_len = self.seq_len

        # key_padding_mask: CLS always valid; fragments masked where padding_mask is False
        cls_padding = torch.zeros(B, 1, dtype=torch.bool, device=device)
        frag_padding = ~padding_mask  # True = pad
        key_padding_mask = torch.cat([cls_padding, frag_padding], dim=1)  # [B, seq_len]

        # Pairwise mask among fragments
        pairwise = self.mask_builder(formula, padding_mask)  # (B, L, L) bool, True = allowed, or None

        if pairwise is None:
            return None, key_padding_mask

        # Build full (B, seq_len, seq_len) allowed mask
        allowed = torch.zeros(B, seq_len, seq_len, dtype=torch.bool, device=device)

        # CLS attends to itself and all valid fragments
        allowed[:, 0, 0] = True
        allowed[:, 0, 1:] = padding_mask  # CLS -> valid fragments

        # All valid fragments attend to CLS
        allowed[:, 1:, 0] = padding_mask  # valid fragments -> CLS

        # Fragment-to-fragment pairwise rule
        allowed[:, 1:, 1:] = pairwise

        # Invert: nn.TransformerEncoder uses True = masked out
        attn_mask = ~allowed  # [B, seq_len, seq_len]

        # Repeat for each attention head: [B * heads, seq_len, seq_len]
        attn_mask = attn_mask.unsqueeze(1).expand(-1, self.heads, -1, -1).reshape(B * self.heads, seq_len, seq_len)

        return attn_mask, key_padding_mask

    def forward(self, batch: TokenBatch) -> torch.Tensor:
        formula = batch.formula
        cont = batch.cont
        cls_formula = batch.cls_formula
        cls_cont = batch.cls_cont
        padding_mask = batch.padding_mask

        if formula.shape[1] != self.max_peaks:
            raise ValueError(
                f"SpectralTokenEncoder expected max_peaks={self.max_peaks}, "
                f"got formula sequence length {formula.shape[1]}."
            )

        # Embed formula features for fragments and CLS
        frag_formula_emb = self.formula_featurizer(formula)  # [B, L, formula_feat_dim]
        cls_formula_emb = self.formula_featurizer(cls_formula)  # [B, formula_feat_dim]

        # Project continuous features
        frag_cont_emb = self.cont_proj(cont)  # [B, L, hidden_dim]
        cls_cont_emb = self.cls_cont_proj(cls_cont)  # [B, hidden_dim]

        # Combine and project to hidden_dim
        frag_emb = self.frag_proj(torch.cat([frag_formula_emb, frag_cont_emb], dim=-1))  # [B, L, hidden_dim]
        cls_emb = self.cls_proj(torch.cat([cls_formula_emb, cls_cont_emb], dim=-1))  # [B, hidden_dim]

        # Stack sequence: [CLS; fragments]
        x = torch.cat([cls_emb.unsqueeze(1), frag_emb], dim=1)  # [B, seq_len, hidden_dim]

        # Add positional encoding
        pe = self.positional_encoding(self.seq_len).to(x.device)
        if pe.numel() > 1 or self.positional_encoding.encoding_type not in (None, "none"):
            x = x + pe.unsqueeze(0)

        # Attention masks
        attn_mask, key_padding_mask = self._build_attention_mask(formula, padding_mask)

        # Transformer
        x = self.transformer(
            x,
            mask=attn_mask,
            src_key_padding_mask=key_padding_mask,
        )  # [B, seq_len, hidden_dim]

        # Pooling
        if self.pooling == "cls":
            pooled = x[:, 0]
        elif self.pooling == "mean":
            # Mean over valid fragment tokens (exclude CLS at index 0)
            frag_tokens = x[:, 1:]  # [B, max_peaks, hidden_dim]
            valid = padding_mask.unsqueeze(-1).float()  # [B, max_peaks, 1]
            pooled = (frag_tokens * valid).sum(dim=1) / (valid.sum(dim=1).clamp(min=1.0))
        elif self.pooling == "max":
            frag_tokens = x[:, 1:]
            # Set padding tokens to large negative so max ignores them
            valid = padding_mask.unsqueeze(-1)  # [B, max_peaks, 1]
            frag_tokens = torch.where(valid, frag_tokens, torch.full_like(frag_tokens, -1e9))
            pooled = frag_tokens.max(dim=1).values
        else:
            raise ValueError(
                f"Unknown pooling '{self.pooling}'. Available: 'cls', 'mean', 'max'."
            )

        return pooled
