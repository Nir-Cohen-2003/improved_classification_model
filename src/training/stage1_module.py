import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import lightning as L
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..configs import (
    EncoderPretrainDataConfig,
    PretrainEncoderConfig,
    PretrainEncoderTrainingConfig,
)
from ..data.mol_annotation import EMBEDDING_DIMS
from ..data.token_dataloader import TokenBatch
from .losses import AsymmetricLoss
from .muon import build_muon_optimizer

logger = logging.getLogger(__name__)
from ..data.augmentation import SpectralAugmenter
from ..model.stage1_model import SpectralTokenRegressor


def _reduce_epoch_metric_total(
    total: float,
    weight: int,
    *,
    device: torch.device,
) -> tuple[float, int]:
    """Return globally summed Stage 1 metric totals and sample weights."""
    distributed = torch.distributed
    if not (distributed.is_available() and distributed.is_initialized()):
        return total, weight

    values = torch.tensor((total, weight), dtype=torch.float64, device=device)
    distributed.all_reduce(values, op=distributed.ReduceOp.SUM)
    return float(values[0].item()), int(values[1].item())


class CosineLoss(nn.Module):
    """Cosine loss for fingerprint targets (applies sigmoid to logits)."""

    def __init__(self, prediction_clip: float = 0.0):
        super().__init__()
        self.prediction_clip = prediction_clip

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Force fp32: sigmoid + cosine_similarity under bf16-mixed lose
        # precision on the denominator norm and can return NaN when the
        # sigmoid output is near-saturated (large logits).
        with torch.autocast(device_type=logits.device.type, enabled=False):
            logits = logits.float()
            probs = torch.sigmoid(logits)
            if self.prediction_clip > 0:
                probs = torch.where(
                    probs < self.prediction_clip,
                    torch.zeros_like(probs),
                    probs,
                )
            cos_sim = F.cosine_similarity(probs, targets.float(), dim=1)
            return (1.0 - cos_sim).mean()


class EmbeddingCosineLoss(nn.Module):
    """Cosine loss for continuous embedding targets (no sigmoid)."""

    def __init__(self):
        super().__init__()

    @staticmethod
    def _check_inputs(pred: torch.Tensor, targets: torch.Tensor) -> None:
        """Validate inputs are finite and have non-zero norm rows."""
        if not torch.isfinite(pred).all():
            nan_cnt = int(torch.isnan(pred).sum().item())
            inf_cnt = int(torch.isinf(pred).sum().item())
            raise RuntimeError(
                f"EmbeddingCosineLoss: non-finite values in pred. "
                f"shape={list(pred.shape)}, NaN count={nan_cnt}, Inf count={inf_cnt}"
            )
        if not torch.isfinite(targets).all():
            nan_cnt = int(torch.isnan(targets).sum().item())
            inf_cnt = int(torch.isinf(targets).sum().item())
            raise RuntimeError(
                f"EmbeddingCosineLoss: non-finite values in targets. "
                f"shape={list(targets.shape)}, NaN count={nan_cnt}, Inf count={inf_cnt}"
            )
        pred_norms = pred.norm(dim=1)
        target_norms = targets.norm(dim=1)
        eps = 1e-12
        zero_pred_rows = (pred_norms < eps).nonzero(as_tuple=True)[0]
        zero_target_rows = (target_norms < eps).nonzero(as_tuple=True)[0]
        if zero_pred_rows.numel() > 0:
            bad_indices = zero_pred_rows.tolist()
            bad_norms = pred_norms[zero_pred_rows].tolist()
            raise RuntimeError(
                f"EmbeddingCosineLoss: near-zero-norm rows in pred. "
                f"Offending row indices={bad_indices}, "
                f"their norms={bad_norms}, "
                f"threshold={eps}. "
                f"The caller should add spectrum IDs if needed."
            )
        if zero_target_rows.numel() > 0:
            bad_indices = zero_target_rows.tolist()
            bad_norms = target_norms[zero_target_rows].tolist()
            raise RuntimeError(
                f"EmbeddingCosineLoss: near-zero-norm rows in targets. "
                f"Offending row indices={bad_indices}, "
                f"their norms={bad_norms}, "
                f"threshold={eps}. "
                f"The caller should add spectrum IDs if needed."
            )

    def forward(self, pred: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Force fp32: cosine_similarity normalizes by the L2 norm of each
        # vector; under bf16-mixed a near-zero-norm row (e.g. a sparse
        # embedding) divides 0/0 and returns NaN, which then propagates.
        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred = pred.float()
            targets_f = targets.float()
            self._check_inputs(pred, targets_f)
            cos_sim = F.cosine_similarity(pred, targets_f, dim=1)
            return (1.0 - cos_sim).mean()


class EmbeddingMSECosineLoss(nn.Module):
    """Combined MSE + Cosine loss for continuous embedding targets (no sigmoid)."""

    def __init__(self):
        super().__init__()

    @staticmethod
    def _check_inputs(pred: torch.Tensor, targets: torch.Tensor) -> None:
        """Validate inputs are finite and have non-zero norm rows."""
        if not torch.isfinite(pred).all():
            nan_cnt = int(torch.isnan(pred).sum().item())
            inf_cnt = int(torch.isinf(pred).sum().item())
            raise RuntimeError(
                f"EmbeddingMSECosineLoss: non-finite values in pred. "
                f"shape={list(pred.shape)}, NaN count={nan_cnt}, Inf count={inf_cnt}"
            )
        if not torch.isfinite(targets).all():
            nan_cnt = int(torch.isnan(targets).sum().item())
            inf_cnt = int(torch.isinf(targets).sum().item())
            raise RuntimeError(
                f"EmbeddingMSECosineLoss: non-finite values in targets. "
                f"shape={list(targets.shape)}, NaN count={nan_cnt}, Inf count={inf_cnt}"
            )
        pred_norms = pred.norm(dim=1)
        target_norms = targets.norm(dim=1)
        eps = 1e-12
        zero_pred_rows = (pred_norms < eps).nonzero(as_tuple=True)[0]
        zero_target_rows = (target_norms < eps).nonzero(as_tuple=True)[0]
        if zero_pred_rows.numel() > 0:
            bad_indices = zero_pred_rows.tolist()
            bad_norms = pred_norms[zero_pred_rows].tolist()
            raise RuntimeError(
                f"EmbeddingMSECosineLoss: near-zero-norm rows in pred. "
                f"Offending row indices={bad_indices}, "
                f"their norms={bad_norms}, "
                f"threshold={eps}. "
                f"The caller should add spectrum IDs if needed."
            )
        if zero_target_rows.numel() > 0:
            bad_indices = zero_target_rows.tolist()
            bad_norms = target_norms[zero_target_rows].tolist()
            raise RuntimeError(
                f"EmbeddingMSECosineLoss: near-zero-norm rows in targets. "
                f"Offending row indices={bad_indices}, "
                f"their norms={bad_norms}, "
                f"threshold={eps}. "
                f"The caller should add spectrum IDs if needed."
            )

    def forward(self, pred: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Force fp32: MSE over a 2048-dim embedding summed with a cosine term
        # can overflow bf16's ~3.4e4 max when the prediction drifts away from
        # the (near-zero) chemeleon targets mid-training; the cosine
        # denominator is also unstable for near-zero-norm rows under bf16.
        with torch.autocast(device_type=pred.device.type, enabled=False):
            pred = pred.float()
            targets_f = targets.float()
            self._check_inputs(pred, targets_f)
            mse = F.mse_loss(pred, targets_f, reduction="mean")
            cos_sim = F.cosine_similarity(pred, targets_f, dim=1)
            cosine = (1.0 - cos_sim).mean()
            return mse + cosine


class TanimotoLoss(nn.Module):
    def __init__(self, prediction_clip: float = 0.0):
        super().__init__()
        self.prediction_clip = prediction_clip

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Force fp32: sigmoid + a sum-of-squares denominator over 2048 dims
        # overflows bf16's ~3.4e4 max when logits drift, and the 1e-6 guard
        # is below bf16's resolution (~1e-2 relative), so the division can
        # produce NaN under bf16-mixed.
        with torch.autocast(device_type=logits.device.type, enabled=False):
            logits = logits.float()
            # Expected logits, convert to probabilities
            probs = torch.sigmoid(logits)
            if self.prediction_clip > 0:
                probs = torch.where(
                    probs < self.prediction_clip,
                    torch.zeros_like(probs),
                    probs,
                )

            # Tanimoto Similarity (Continuous)
            dot_prod = (probs * targets).sum(dim=1)
            a_sq = (probs * probs).sum(dim=1)
            b_sq = (targets * targets).sum(dim=1)

            denom = a_sq + b_sq - dot_prod
            tanimoto = dot_prod / (denom + 1e-6)

            return (1.0 - tanimoto).mean()


class ClippedBCEWithLogitsLoss(nn.Module):
    """BCE loss with optional probability clipping for very low predictions."""

    def __init__(self, prediction_clip: float = 0.0, eps: float = 1e-8):
        super().__init__()
        self.prediction_clip = prediction_clip
        self.eps = eps

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Force fp32: log of clamped sigmoid probabilities under bf16 loses
        # precision near 0/1 (the clamp eps=1e-8 is below bf16 resolution),
        # producing -inf or NaN gradients through saturated logits.
        with torch.autocast(device_type=logits.device.type, enabled=False):
            logits = logits.float()
            probs = torch.sigmoid(logits)
            if self.prediction_clip > 0:
                probs = torch.where(
                    probs < self.prediction_clip,
                    torch.zeros_like(probs),
                    probs,
                )
            loss = -(
                targets * torch.log(probs.clamp(min=self.eps))
                + (1.0 - targets) * torch.log((1.0 - probs).clamp(min=self.eps))
            )
            return loss.mean()


class BarlowTwinsLoss(nn.Module):
    def __init__(self, lambda_coeff: float = 0.005):
        super().__init__()
        self.lambda_coeff = lambda_coeff

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        # z1, z2: [batch_size, feature_dim]
        # Force fp32: std()/mean() normalization with eps=1e-6 is unstable under bf16.
        with torch.autocast(device_type=z1.device.type, enabled=False):
            z1 = z1.float()
            z2 = z2.float()
            # Normalize representations along the batch dimension
            z1_norm = (z1 - z1.mean(0)) / (z1.std(0) + 1e-6)
            z2_norm = (z2 - z2.mean(0)) / (z2.std(0) + 1e-6)

            # Cross-correlation matrix
            c = torch.mm(z1_norm.T, z2_norm)
            c = c / z1.size(0)

            # Loss
            on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
            off_diag = off_diagonal(c).pow_(2).sum()

            loss = on_diag + self.lambda_coeff * off_diag
            return loss


def off_diagonal(x):
    # return a flattened view of the off-diagonal elements of a square matrix
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


class NTXentLoss(nn.Module):
    def __init__(self, temperature: float = 0.1, positive_mode: str = "both"):
        super().__init__()
        self.temperature = temperature
        self.positive_mode = positive_mode

    def _create_augmentation_pairs(
        self, batch_size: int, device: torch.device
    ) -> torch.Tensor:
        """Creates mask where (i, i+B) and (i+B, i) are positive."""
        mask = torch.zeros(2 * batch_size, 2 * batch_size, device=device)
        for i in range(batch_size):
            mask[i, i + batch_size] = 1
            mask[i + batch_size, i] = 1
        return mask

    def _create_same_molecule_pairs(
        self, mol_labels: torch.Tensor, batch_size: int, device: torch.device
    ) -> torch.Tensor:
        """Creates mask where same-molecule pairs are positive."""
        labels = mol_labels.view(-1, 1) == mol_labels.view(1, -1)
        full_labels = labels.repeat(2, 2).float()
        full_labels = full_labels - torch.eye(2 * batch_size, device=device)
        return full_labels

    def _create_both_pairs(
        self, mol_labels: torch.Tensor, batch_size: int, device: torch.device
    ) -> torch.Tensor:
        """Creates mask including both augmentation and same-molecule pairs."""
        aug_mask = self._create_augmentation_pairs(batch_size, device)
        mol_mask = self._create_same_molecule_pairs(mol_labels, batch_size, device)
        return torch.clamp(aug_mask + mol_mask, 0, 1)

    def forward(
        self,
        z1: torch.Tensor,
        z2: torch.Tensor,
        mol_labels: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        z1: representations of view 1 (original)
        z2: representations of view 2 (augmented)
        mol_labels: [batch_size] - if provided, use supervised contrastive loss (isomers/same molecule)
        """
        # Force fp32: the [2B,2B] similarity matrix is masked with -9e15 then
        # passed through exp/log (log-sum-exp); bf16's range/precision breaks this.
        with torch.autocast(device_type=z1.device.type, enabled=False):
            z1 = z1.float()
            z2 = z2.float()
            batch_size = z1.size(0)
            device = z1.device

            # Normalize features
            z1 = F.normalize(z1, dim=1)
            z2 = F.normalize(z2, dim=1)

            # Concatenate features: [2*B, D]
            features = torch.cat([z1, z2], dim=0)

            # Similarity matrix: [2*B, 2*B]
            logits = torch.matmul(features, features.T) / self.temperature

            # Mask self-similarity
            mask = torch.eye(2 * batch_size, dtype=torch.bool, device=device)
            logits = logits.masked_fill(mask, -9e15)

            # Create positive pairs mask based on mode
            if self.positive_mode == "augmentation":
                # Only (i, i+B) pairs are positive
                pos_mask = self._create_augmentation_pairs(batch_size, device)
            elif self.positive_mode == "same_molecule":
                if mol_labels is None:
                    raise ValueError(
                        "mol_labels required for 'same_molecule' positive_mode"
                    )
                pos_mask = self._create_same_molecule_pairs(mol_labels, batch_size, device)
            elif self.positive_mode == "both":
                if mol_labels is None:
                    # Fall back to augmentation-only if no mol_labels
                    pos_mask = self._create_augmentation_pairs(batch_size, device)
                else:
                    pos_mask = self._create_both_pairs(mol_labels, batch_size, device)
            else:
                raise ValueError(f"Unknown positive_mode: {self.positive_mode}")

            # Log-sum-exp trick for numerical stability
            exp_logits = torch.exp(logits)

            # Sum of all exp_logits (denominator)
            denom = exp_logits.sum(dim=1, keepdim=True)

            # Log prob
            log_prob = logits - torch.log(denom + 1e-6)

            # Compute mean log-likelihood over positive pairs
            mask_pos_pairs_sum = pos_mask.sum(dim=1)

            # Avoid division by zero
            mask_pos_pairs_sum = torch.where(
                mask_pos_pairs_sum > 0,
                mask_pos_pairs_sum,
                torch.ones_like(mask_pos_pairs_sum),
            )

            mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / mask_pos_pairs_sum

            # Loss
            loss = -mean_log_prob_pos.mean()
            return loss


class Stage1LitModule(L.LightningModule):
    ssl_criterion: Optional[Union[BarlowTwinsLoss, NTXentLoss]]
    fp_criterion: Union[
        TanimotoLoss, CosineLoss, EmbeddingCosineLoss, EmbeddingMSECosineLoss,
        nn.BCEWithLogitsLoss, ClippedBCEWithLogitsLoss, nn.MSELoss,
        AsymmetricLoss, Dict[str, Any]
    ]
    augmenter: Optional[SpectralAugmenter]

    def __init__(
        self,
        model_config: PretrainEncoderConfig,
        training_config: PretrainEncoderTrainingConfig,
        data_config: EncoderPretrainDataConfig,
        norm_vec_formula_elements: torch.Tensor,
        max_dbe_val: torch.Tensor,
        target_dim: int,
        model: Optional[SpectralTokenRegressor] = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=["norm_vec_formula_elements", "max_dbe_val", "model"])

        self.model_config = model_config
        self.training_config = training_config
        self.data_config = data_config
        self.eval_prefix = "test"
        self.fbeta_metric_name = "fbeta_1.0"
        self.last_epoch_metrics = {"train": {}, "val": {}, "test": {}}
        # EpochMetricsLogger consumes this module-owned history only after the
        # validation hook has finalized both split accumulators.  Stage 1 does
        # not use the finetune global-best final report contract.
        self.finalized_epoch_metrics: list[dict[str, Any]] = []
        self.final_metrics_history_enabled = False
        self._epoch_metric_totals: dict[str, dict[str, float]] = {
            "train": {},
            "val": {},
        }
        self._epoch_metric_weights: dict[str, dict[str, int]] = {
            "train": {},
            "val": {},
        }

        # Detect multi-target mode
        self.is_multi_target = training_config.multi_target is not None
        if not self.is_multi_target:
            # Single-target: determine if target is an embedding (continuous vector) or fingerprint (bit vector)
            self.is_embedding_target = training_config.train_annotation in EMBEDDING_DIMS

        # Determine if SSL should be used
        self.use_ssl = training_config.use_ssl and training_config.ssl_weight > 0
        self.ssl_method = training_config.ssl_method

        # Log if using Barlow Twins with exclusive batches (automatically enabled for Barlow Twins)
        if self.ssl_method == "barlow_twins":
            print(
                "[Stage1LitModule] Barlow Twins SSL method detected - molecule-exclusive batches will be used"
            )

        if model_config.mask_logic is None:
            raise ValueError(
                f"PretrainEncoderConfig.mask_logic is required for Stage1LitModule. "
                f"Got None in config: {model_config}"
            )

        if model is None:
            self.model = SpectralTokenRegressor(
                config=model_config,
                norm_vec_formula_elements=norm_vec_formula_elements,
                max_dbe_val=max_dbe_val,
                mask_logic=model_config.mask_logic,
                target_dim=target_dim,
                projection_dim=model_config.projection_dim,
                use_projection_head=self.use_ssl,
            )
        else:
            self.model = model

        # Register gradient NaN hooks on all trainable parameters.
        self._register_grad_nan_hooks()

        if self.use_ssl:
            # Only create augmenter if SSL is enabled
            self.augmenter = SpectralAugmenter(
                prob=training_config.aug_prob,
                noise_std=training_config.aug_noise_std,
            )

            # Only create SSL criterion if SSL is enabled
            if self.ssl_method == "barlow_twins":
                self.ssl_criterion = BarlowTwinsLoss()
            else:
                self.ssl_criterion = NTXentLoss(
                    temperature=training_config.temperature,
                    positive_mode=training_config.positive_mode,
                )
        else:
            self.augmenter = None
            self.ssl_criterion = None
            print(
                "[Stage1LitModule] SSL disabled: skipping projection head, augmenter, and SSL loss"
            )

        # Loss selection based on target type
        if self.is_multi_target:
            # Multi-target mode: build per-target criteria
            self.target_names = list(training_config.multi_target)
            self.target_weights = {
                name: w
                for name, w in zip(
                    self.target_names, training_config.multi_target_weights
                )
            }
            self.normalize_losses = training_config.normalize_losses

            self.fp_criterion = {}
            for target in self.target_names:
                prediction_clip = training_config.prediction_clip
                if target in EMBEDDING_DIMS:
                    embedding_loss_type = training_config.embedding_loss_type
                    if embedding_loss_type == "cosine":
                        self.fp_criterion[target] = EmbeddingCosineLoss()
                    elif embedding_loss_type == "mse":
                        self.fp_criterion[target] = nn.MSELoss()
                    elif embedding_loss_type == "mse_cosine":
                        self.fp_criterion[target] = EmbeddingMSECosineLoss()
                    else:
                        raise ValueError(
                            f"Invalid embedding_loss_type '{embedding_loss_type}' for "
                            f"multi-target '{target}'. Must be one of: 'mse', 'cosine', "
                            f"'mse_cosine'. multi_target={self.target_names}"
                        )
                else:
                    loss_type = training_config.fingerprint_loss_type
                    if loss_type == "tanimoto":
                        self.fp_criterion[target] = TanimotoLoss(
                            prediction_clip=prediction_clip
                        )
                    elif loss_type == "cosine":
                        self.fp_criterion[target] = CosineLoss(
                            prediction_clip=prediction_clip
                        )
                    elif loss_type == "asl":
                        self.fp_criterion[target] = AsymmetricLoss(
                            gamma_neg=training_config.asl_gamma_neg,
                            gamma_pos=training_config.asl_gamma_pos,
                            clip=None,
                            pos_penalty=training_config.asl_pos_penalty,
                            prediction_clip=prediction_clip,
                        )
                    else:
                        if prediction_clip > 0:
                            self.fp_criterion[target] = ClippedBCEWithLogitsLoss(
                                prediction_clip=prediction_clip
                            )
                        else:
                            self.fp_criterion[target] = nn.BCEWithLogitsLoss()
                display_clip = prediction_clip if target not in EMBEDDING_DIMS else "N/A"
                print(
                    f"[Stage1LitModule] Using {self.fp_criterion[target].__class__.__name__} "
                    f"for target '{target}'"
                    f"(prediction_clip={display_clip})"
                )

            # Init per-epoch tracking state for loss normalization
            self._epoch_target_loss_sum = {target: 0.0 for target in self.target_names}
            self._epoch_target_count = 0
            self._prev_epoch_target_loss = {target: 1.0 for target in self.target_names}
        elif self.is_embedding_target:
            # Embedding targets: only MSE or Cosine are allowed
            embedding_loss_type = training_config.embedding_loss_type
            if embedding_loss_type == "cosine":
                self.fp_criterion = EmbeddingCosineLoss()
                print(
                    f"[Stage1LitModule] Using EmbeddingCosineLoss for target '{training_config.train_annotation}'"
                )
            elif embedding_loss_type == "mse":
                self.fp_criterion = nn.MSELoss()
                print(
                    f"[Stage1LitModule] Using MSELoss for target '{training_config.train_annotation}'"
                )
            elif embedding_loss_type == "mse_cosine":
                self.fp_criterion = EmbeddingMSECosineLoss()
                print(
                    f"[Stage1LitModule] Using EmbeddingMSECosineLoss for target '{training_config.train_annotation}'"
                )
            else:
                raise ValueError(
                    f"Invalid embedding_loss_type '{embedding_loss_type}' for embedding target. "
                    f"Must be one of: 'mse', 'cosine', 'mse_cosine'."
                )
        else:
            # Fingerprint / class targets: existing loss selection
            loss_type = training_config.fingerprint_loss_type
            prediction_clip = training_config.prediction_clip
            if loss_type == "tanimoto":
                self.fp_criterion = TanimotoLoss(prediction_clip=prediction_clip)
            elif loss_type == "cosine":
                self.fp_criterion = CosineLoss(prediction_clip=prediction_clip)
            elif loss_type == "asl":
                # For pretraining, disable ASL's internal clip and use the universal
                # prediction_clip instead.
                self.fp_criterion = AsymmetricLoss(
                    gamma_neg=training_config.asl_gamma_neg,
                    gamma_pos=training_config.asl_gamma_pos,
                    clip=None,
                    pos_penalty=training_config.asl_pos_penalty,
                    prediction_clip=prediction_clip,
                )
            else:
                if prediction_clip > 0:
                    self.fp_criterion = ClippedBCEWithLogitsLoss(
                        prediction_clip=prediction_clip
                    )
                else:
                    self.fp_criterion = nn.BCEWithLogitsLoss()
            print(
                f"[Stage1LitModule] Using {self.fp_criterion.__class__.__name__} "
                f"for target '{training_config.train_annotation}'"
                f"(prediction_clip={prediction_clip})"
            )

    def _register_grad_nan_hooks(self) -> None:
        """Register backward hooks that detect NaN gradients.

        Every requires_grad parameter in the model gets a hook that raises
        RuntimeError if a NaN/Inf gradient is detected, reporting the parameter
        name, NaN count, and finite gradient range/norm.
        """
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            pname = name  # captured in closure

            def _hook(grad: torch.Tensor | None, _pname: str = pname) -> None:
                if grad is None:
                    return
                if not torch.isfinite(grad).all():
                    nan_cnt = int(torch.isnan(grad).sum().item())
                    inf_cnt = int(torch.isinf(grad).sum().item())
                    finite_vals = grad[torch.isfinite(grad)]
                    if finite_vals.numel() > 0:
                        grad_range = (
                            f"range=[{finite_vals.min().item():.6e}, {finite_vals.max().item():.6e}], "
                            f"norm={finite_vals.norm().item():.6e}"
                        )
                    else:
                        grad_range = "range=[], norm=0"
                    raise RuntimeError(
                        f"NaN gradient detected on parameter '{_pname}'. "
                        f"NaN count={nan_cnt}, Inf count={inf_cnt}, "
                        f"grad shape={list(grad.shape)}, {grad_range}. "
                        f"This indicates numerical instability in the backward pass."
                    )

            param.register_hook(_hook)

    def configure_optimizers(self):
        cfg = self.training_config
        opt_name = cfg.optimizer.lower()
        lr = cfg.lr
        wd = cfg.weight_decay

        if opt_name == "adam":
            optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=wd)
        elif opt_name == "adamw":
            optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=wd)
        elif opt_name == "sgd":
            optimizer = torch.optim.SGD(
                self.parameters(), lr=lr, momentum=cfg.momentum, weight_decay=wd
            )
        elif opt_name == "muon":
            optimizer = build_muon_optimizer(
                self.parameters(),
                lr=lr,
                weight_decay=wd,
                momentum=cfg.momentum,
            )
        else:
            raise ValueError(
                f"Unsupported optimizer '{cfg.optimizer}' in Stage 1 training config. "
                f"Supported optimizers: adam, adamw, sgd, muon."
            )

        if cfg.scheduler:
            scheduler_cls = getattr(torch.optim.lr_scheduler, cfg.scheduler)
            scheduler = scheduler_cls(optimizer)  # Add args if needed
            return [optimizer], [scheduler]

        return optimizer

    def _check_finite_tensor(
        self,
        tensor: torch.Tensor,
        label: str,
        batch_idx: int,
        spectrum_ids: Optional[torch.Tensor] = None,
    ) -> None:
        """Assert tensor entries are all finite, raising a verbose RuntimeError if not."""
        if not torch.isfinite(tensor).all():
            nan_count = int(torch.isnan(tensor).sum().item())
            inf_count = int(torch.isinf(tensor).sum().item())
            finite_vals = tensor[torch.isfinite(tensor)]
            finite_range = (
                f"[{finite_vals.min().item():.6e}, {finite_vals.max().item():.6e}]"
                if finite_vals.numel() > 0
                else "[]"
            )
            # Find first offending rows
            offending_mask = ~torch.isfinite(tensor)
            if tensor.dim() >= 2:
                offending_rows = torch.any(offending_mask, dim=1).nonzero(as_tuple=True)[0]
                first_offending = offending_rows[:5].tolist() if offending_rows.numel() > 0 else []
            else:
                first_offending = offending_mask.nonzero(as_tuple=True)[0][:5].tolist()

            sid_info = ""
            if spectrum_ids is not None and first_offending:
                sid_list = spectrum_ids[first_offending].tolist() if isinstance(first_offending, list) else []
                sid_info = f", offending spectrum_ids={sid_list}"

            raise RuntimeError(
                f"Non-finite tensor detected in training_step: {label}. "
                f"batch_idx={batch_idx}, shape={list(tensor.shape)}, "
                f"NaN count={nan_count}, Inf count={inf_count}, "
                f"finite_range={finite_range}, "
                f"first offending rows (up to 5)={first_offending}{sid_info}"
            )

    def log(self, name: str, value: Any, *args: Any, **kwargs: Any):
        """Log a Lightning metric and retain its authoritative epoch average.

        Lightning's callback hooks run before this module's validation hook,
        so the pretraining history cannot be assembled by a reporting
        callback from ``callback_metrics``.  Recording the same weighted
        ``on_epoch`` values at their source keeps the snapshot independent of
        callback ordering and excludes batch-only metrics.
        """
        if kwargs.get("on_epoch", False):
            split, separator, metric_name = name.partition("/")
            if separator and split in self._epoch_metric_totals:
                if isinstance(value, torch.Tensor):
                    scalar = float(value.detach().float().item())
                else:
                    scalar = float(value)
                batch_size = kwargs.get("batch_size", 1)
                if batch_size is None:
                    batch_size = 1
                batch_size = int(batch_size)
                if batch_size <= 0:
                    raise ValueError(
                        f"Stage1 epoch metric '{name}' received invalid batch_size={batch_size}; "
                        "expected a positive integer for weighted epoch aggregation."
                    )
                self._epoch_metric_totals[split][metric_name] = (
                    self._epoch_metric_totals[split].get(metric_name, 0.0)
                    + scalar * batch_size
                )
                self._epoch_metric_weights[split][metric_name] = (
                    self._epoch_metric_weights[split].get(metric_name, 0)
                    + batch_size
                )
        return super().log(name, value, *args, **kwargs)

    def training_step(self, batch: TokenBatch, batch_idx: int) -> torch.Tensor:
        torch.compiler.cudagraph_mark_step_begin()
        total_loss = torch.tensor(0.0, device=self.device)
        batch_size = len(batch)

        if self.use_ssl:
            # View 1: original; View 2: augmented
            if self.augmenter is None:
                raise RuntimeError(
                    "Augmenter is required for SSL but was not initialized. "
                    f"use_ssl={self.use_ssl}, ssl_method={self.ssl_method}"
                )
            batch_aug = self.augmenter(batch)

            # Forward View 1
            fp_pred_1, proj_1 = self.model(batch)

            # Forward View 2
            fp_pred_2, proj_2 = self.model(batch_aug)

            # --- SSL Loss ---
            if (
                self.training_config.ssl_weight > 0
                and self.current_epoch >= self.training_config.ssl_start_epoch
            ):
                if self.ssl_criterion is None:
                    raise RuntimeError(
                        "SSL criterion is required when ssl_weight > 0. "
                        f"ssl_method={self.ssl_method}, ssl_weight={self.training_config.ssl_weight}"
                    )
                if self.ssl_method == "barlow_twins":
                    loss_ssl = self.ssl_criterion(proj_1, proj_2)
                else:  # contrastive
                    loss_ssl = self.ssl_criterion(proj_1, proj_2, mol_labels=None)

                self.log(
                    "train/loss_ssl",
                    loss_ssl,
                    batch_size=batch_size,
                    on_step=True,
                    on_epoch=True,
                    prog_bar=True,
                )
                total_loss += self.training_config.ssl_weight * loss_ssl
        else:
            # Just single forward pass for fingerprint prediction
            fp_pred_1, _ = self.model(batch)

        # --- Row-wise reduction by molecule when pooling is on ---
        pooling_strategy = self.model_config.pooling_strategy
        mol_label_for_pooling = None
        if pooling_strategy is not None:
            assert batch.mol_label is not None, (
                "pooling_strategy is set but batch.mol_label is None. "
                "Ensure require_mol_label=True and MoleculeGroupingBatchSampler "
                "are enabled when pooling_strategy is not None."
            )
            mol_label_for_pooling = batch.mol_label

        # --- Multi-target loss computation ---
        if self.is_multi_target:
            target_logits = fp_pred_1  # dict from model forward

            if batch.multi_y is None:
                raise RuntimeError(
                    f"Multi-target mode requires batch.multi_y to be set. "
                    f"Expected targets for: {self.target_names}. "
                    f"Got None. This indicates the dataloader has not been "
                    f"configured for multi-target training."
                )

            missing = [t for t in self.target_names if t not in batch.multi_y]
            if missing:
                raise RuntimeError(
                    f"Multi-target batch is missing targets: {missing}. "
                    f"Expected all of {self.target_names}. "
                    f"Available in batch.multi_y: {list(batch.multi_y.keys())}"
                )

            # Determine molecule count for batch_size logging (M when pooling, B otherwise)
            bs_for_multi = batch_size
            if pooling_strategy is not None:
                # Use first target's logits shape to get molecule count M
                first_target = self.target_names[0]
                bs_for_multi = target_logits[first_target].shape[0]

            for target in self.target_names:
                logits = target_logits[target]
                targets = batch.multi_y[target]

                # Row-wise reduction by molecule when pooling is on
                if mol_label_for_pooling is not None:
                    from src.model.pooling import reduce_labels_by_mol_torch

                    targets, _, _ = reduce_labels_by_mol_torch(
                        targets, None, mol_label_for_pooling
                    )

                if logits.shape != targets.shape:
                    raise RuntimeError(
                        f"Target shape mismatch for target '{target}' in training_step. "
                        f"Expected prediction shape {logits.shape}, "
                        f"but got target shape {targets.shape}. "
                        f"multi_target={self.target_names}, "
                        f"target_weights={self.target_weights}"
                    )

                self._check_finite_tensor(
                    logits, f"logits[{target}]", batch_idx, spectrum_ids=batch.spectrum_id
                )
                self._check_finite_tensor(
                    targets, f"targets[{target}]", batch_idx, spectrum_ids=batch.spectrum_id
                )

                loss_t = self.fp_criterion[target](logits, targets.float())

                if not torch.isfinite(loss_t):
                    raise RuntimeError(
                        f"Non-finite loss for target '{target}' in training_step. "
                        f"batch_idx={batch_idx}, "
                        f"loss_t={loss_t.item() if loss_t.numel() == 1 else loss_t.tolist()}, "
                        f"multi_target={self.target_names}"
                    )

                self.log(
                    f"train/loss_{target}",
                    loss_t,
                    batch_size=bs_for_multi,
                    on_step=True,
                    on_epoch=True,
                )

                effective_weight = self.target_weights[target]
                if self.normalize_losses:
                    effective_weight = effective_weight / (
                        self._prev_epoch_target_loss[target] + 1e-8
                    )

                weighted_loss_t = effective_weight * loss_t
                total_loss = total_loss + weighted_loss_t

                # Accumulate running sum for epoch-end normalization
                self._epoch_target_loss_sum[target] = (
                    self._epoch_target_loss_sum[target] + loss_t.detach().item() * bs_for_multi
                )

            self._epoch_target_count += bs_for_multi

            if not total_loss.requires_grad:
                ssl_active = (
                    self.use_ssl
                    and self.training_config.ssl_weight > 0
                    and self.current_epoch >= self.training_config.ssl_start_epoch
                )
                raise RuntimeError(
                    f"No trainable loss was computed in training_step (multi-target). "
                    f"SSL active: {ssl_active}, "
                    f"multi_target: {self.target_names}, "
                    f"target_weights: {self.target_weights}, "
                    f"normalize_losses: {self.normalize_losses}. "
                    f"At least one loss component must be active and differentiable."
                )

            self.log(
                "train/loss",
                total_loss,
                batch_size=bs_for_multi,
                on_step=True,
                on_epoch=True,
            )
            return total_loss

        # --- Assert predictions are finite ---
        self._check_finite_tensor(
            fp_pred_1, "fp_pred_1 (model output)", batch_idx, spectrum_ids=batch.spectrum_id
        )

        # --- Target Loss (always active) ---
        targets = batch.y
        if targets is None:
            raise RuntimeError(
                f"Batch is missing targets (batch.y is None) during pretraining. "
                f"train_annotation={self.training_config.train_annotation}"
            )

        # Row-wise reduction by molecule when pooling is on
        if mol_label_for_pooling is not None:
            from src.model.pooling import reduce_labels_by_mol_torch

            targets, _, _ = reduce_labels_by_mol_torch(
                targets, None, mol_label_for_pooling
            )

        if targets.shape != fp_pred_1.shape:
            raise RuntimeError(
                f"Target shape mismatch in training_step. "
                f"Expected prediction shape {fp_pred_1.shape}, "
                f"but got target shape {targets.shape}. "
                f"train_annotation={self.training_config.train_annotation}"
            )

        # --- Assert targets are finite ---
        self._check_finite_tensor(targets, "batch.y (targets)", batch_idx, spectrum_ids=batch.spectrum_id)

        loss_fp = self.fp_criterion(fp_pred_1, targets.float())

        # --- Assert loss is finite ---
        if not torch.isfinite(loss_fp):
            raise RuntimeError(
                f"Non-finite fingerprint loss in training_step. "
                f"batch_idx={batch_idx}, loss_fp={loss_fp.item() if loss_fp.numel() == 1 else loss_fp.tolist()}, "
                f"train_annotation={self.training_config.train_annotation}, "
                f"is_embedding_target={self.is_embedding_target}, "
                f"fp_pred_1 shape={list(fp_pred_1.shape)}, targets shape={list(targets.shape)}"
            )
        bs_for_log = fp_pred_1.shape[0] if pooling_strategy is not None else batch_size
        self.log(
            "train/loss_fp",
            loss_fp,
            batch_size=bs_for_log,
            on_step=True,
            on_epoch=True,
            prog_bar=True,
        )
        total_loss += loss_fp

        if not total_loss.requires_grad:
            ssl_active = (
                self.use_ssl
                and self.training_config.ssl_weight > 0
                and self.current_epoch >= self.training_config.ssl_start_epoch
            )
            raise RuntimeError(
                f"No trainable loss was computed in training_step. "
                f"SSL active: {ssl_active}, "
                f"is_embedding_target: {self.is_embedding_target}, "
                f"batch.y shape: {(batch.y.shape if batch.y is not None else 'None')}, "
                f"fp_pred_1 shape: {fp_pred_1.shape}, "
                f"ssl_weight={self.training_config.ssl_weight}, "
                f"ssl_start_epoch={self.training_config.ssl_start_epoch}, "
                f"current_epoch={self.current_epoch}. "
                f"At least one loss component must be active and differentiable."
            )

        self.log(
            "train/loss",
            total_loss,
            batch_size=bs_for_log,
            on_step=True,
            on_epoch=True,
        )
        return total_loss

    def on_train_epoch_end(self):
        """Epoch-end normalization of per-target losses for multi-target training."""
        if self.is_multi_target:
            if self.normalize_losses and self.current_epoch > 0:
                for target in self.target_names:
                    avg = self._epoch_target_loss_sum[target] / self._epoch_target_count
                    self._prev_epoch_target_loss[target] = avg
            # Reset accumulators for next epoch
            for target in self.target_names:
                self._epoch_target_loss_sum[target] = 0.0
            self._epoch_target_count = 0

    def _finalize_epoch_metrics(self) -> None:
        """Publish one epoch snapshot from source-owned weighted averages."""
        finalized: dict[str, dict[str, float]] = {"train": {}, "val": {}}
        for split in ("train", "val"):
            # Lightning's callback_metrics are global, but the source-owned
            # Python accumulators below are rank-local. Reduce numerator and
            # denominator together before creating the finalized snapshot.
            metric_names = sorted(
                set(self._epoch_metric_totals[split])
                | set(self._epoch_metric_weights[split])
            )
            for metric_name in metric_names:
                total = self._epoch_metric_totals[split].get(metric_name, 0.0)
                weight = self._epoch_metric_weights[split].get(metric_name, 0)
                total, weight = _reduce_epoch_metric_total(
                    total, weight, device=self.device
                )
                if weight <= 0:
                    raise RuntimeError(
                        f"Stage1 metric '{split}/{metric_name}' has non-positive epoch weight={weight}; "
                        f"local_totals={self._epoch_metric_totals[split]}, "
                        f"local_weights={self._epoch_metric_weights[split]}"
                    )
                finalized[split][metric_name] = total / weight
            self.last_epoch_metrics[split] = finalized[split]

        trainer = getattr(self, "_trainer", None)
        if trainer is None or not getattr(trainer, "sanity_checking", False):
            epoch = int(self.current_epoch)
            if not self.finalized_epoch_metrics or self.finalized_epoch_metrics[-1]["epoch"] != epoch:
                self.finalized_epoch_metrics.append(
                    {
                        "epoch": epoch,
                        "train": dict(finalized["train"]),
                        "val": dict(finalized["val"]),
                    }
                )
        self._epoch_metric_totals = {"train": {}, "val": {}}
        self._epoch_metric_weights = {"train": {}, "val": {}}

    def _log_fp_metrics(self, batch: TokenBatch, prefix: str):
        torch.compiler.cudagraph_mark_step_begin()
        batch_size = len(batch)
        pooling_strategy = self.model_config.pooling_strategy

        # Determine mol_label for pooling reduction
        mol_label_for_pooling = None
        if pooling_strategy is not None:
            assert batch.mol_label is not None, (
                "pooling_strategy is set but batch.mol_label is None in _log_fp_metrics. "
                "Ensure require_mol_label=True and MoleculeGroupingBatchSampler "
                "are enabled when pooling_strategy is not None."
            )
            mol_label_for_pooling = batch.mol_label

        if self.is_multi_target:
            target_logits, _ = self.model(batch)
            if batch.multi_y is None:
                # No multi-target data available; skip silently
                return

            # Determine molecule count for batch_size logging
            bs_for_metrics = batch_size
            if pooling_strategy is not None and self.target_names:
                bs_for_metrics = target_logits[self.target_names[0]].shape[0]

            for target in self.target_names:
                if target not in batch.multi_y:
                    continue

                targets = batch.multi_y[target]
                pred = target_logits[target]

                # Row-wise reduction by molecule when pooling is on
                if mol_label_for_pooling is not None:
                    from src.model.pooling import reduce_labels_by_mol_torch

                    targets, _, _ = reduce_labels_by_mol_torch(
                        targets, None, mol_label_for_pooling
                    )

                if target in EMBEDDING_DIMS:
                    # Embedding metrics: raw predictions (no sigmoid)
                    mse = F.mse_loss(pred, targets.float())
                    self.log(
                        f"{prefix}/{target}/mse",
                        mse,
                        batch_size=bs_for_metrics,
                        on_epoch=True,
                        prog_bar=False,
                    )

                    cos_sim = F.cosine_similarity(pred, targets.float(), dim=1).mean()
                    self.log(
                        f"{prefix}/{target}/cosine_sim",
                        cos_sim,
                        batch_size=bs_for_metrics,
                        on_epoch=True,
                        prog_bar=False,
                    )

                    loss_fp = self.fp_criterion[target](pred, targets.float())
                    self.log(
                        f"{prefix}/{target}/loss_fp",
                        loss_fp,
                        batch_size=bs_for_metrics,
                        on_epoch=True,
                    )
                else:
                    # Fingerprint targets: sigmoid + bit-based metrics
                    probs = torch.sigmoid(pred)

                    cos_sim = F.cosine_similarity(probs, targets.float(), dim=1).mean()
                    self.log(
                        f"{prefix}/{target}/cosine_sim",
                        cos_sim,
                        batch_size=bs_for_metrics,
                        on_epoch=True,
                        prog_bar=False,
                    )

                    # Tanimoto Similarity (rounded)
                    threshold = self.training_config.tanimoto_threshold
                    fp_rounded = (probs >= threshold).float()
                    dot_prod = (fp_rounded * targets).sum(dim=1)
                    a_sq = (fp_rounded * fp_rounded).sum(dim=1)
                    b_sq = (targets * targets).sum(dim=1)

                    denom = a_sq + b_sq - dot_prod
                    tanimoto = dot_prod / (denom + 1e-6)
                    self.log(
                        f"{prefix}/{target}/tanimoto_sim",
                        tanimoto.mean(),
                        batch_size=bs_for_metrics,
                        on_epoch=True,
                        prog_bar=False,
                    )

                    loss_fp = self.fp_criterion[target](pred, targets.float())
                    self.log(
                        f"{prefix}/{target}/loss_fp",
                        loss_fp,
                        batch_size=bs_for_metrics,
                        on_epoch=True,
                    )
            return

        targets = batch.y

        if targets is None:
            return

        if self.is_embedding_target:
            # Embedding targets: raw predictions (no sigmoid)
            fp_pred, _ = self.model(batch)

            # Row-wise reduction by molecule when pooling is on
            if mol_label_for_pooling is not None:
                from src.model.pooling import reduce_labels_by_mol_torch

                targets, _, _ = reduce_labels_by_mol_torch(
                    targets, None, mol_label_for_pooling
                )

            if targets.shape != fp_pred.shape:
                logger.warning(
                    f"Skipping embedding metrics: shape mismatch. "
                    f"targets shape: {targets.shape}, fp_pred shape: {fp_pred.shape}"
                )
                return

            bs_for_metrics = fp_pred.shape[0] if pooling_strategy is not None else batch_size

            # MSE
            mse = F.mse_loss(fp_pred, targets.float())
            self.log(
                f"{prefix}/mse",
                mse,
                batch_size=bs_for_metrics,
                on_epoch=True,
                prog_bar=True,
            )

            # Cosine Similarity (no sigmoid)
            cos_sim = F.cosine_similarity(fp_pred, targets.float(), dim=1).mean()
            self.log(
                f"{prefix}/cosine_sim",
                cos_sim,
                batch_size=bs_for_metrics,
                on_epoch=True,
            )

            # Loss (same as training)
            loss_fp = self.fp_criterion(fp_pred, targets.float())
            self.log(
                f"{prefix}/loss_fp", loss_fp, batch_size=bs_for_metrics, on_epoch=True
            )
        else:
            # Fingerprint targets: sigmoid + bit-based metrics
            fp_probs = self.model.predict(batch)

            # Row-wise reduction by molecule when pooling is on
            if mol_label_for_pooling is not None:
                from src.model.pooling import reduce_labels_by_mol_torch

                targets, _, _ = reduce_labels_by_mol_torch(
                    targets, None, mol_label_for_pooling
                )

            if targets.shape != fp_probs.shape:
                logger.warning(
                    f"Skipping fingerprint metrics: shape mismatch. "
                    f"targets shape: {targets.shape}, fp_probs shape: {fp_probs.shape}"
                )
                return

            bs_for_metrics = fp_probs.shape[0] if pooling_strategy is not None else batch_size

            # Cosine Similarity (continuous)
            cos_sim = F.cosine_similarity(fp_probs, targets.float(), dim=1).mean()
            self.log(
                f"{prefix}/cosine_sim",
                cos_sim,
                batch_size=bs_for_metrics,
                on_epoch=True,
            )

            # Tanimoto Similarity (rounded)
            threshold = self.training_config.tanimoto_threshold
            fp_rounded = (fp_probs >= threshold).float()
            dot_prod = (fp_rounded * targets).sum(dim=1)
            a_sq = (fp_rounded * fp_rounded).sum(dim=1)
            b_sq = (targets * targets).sum(dim=1)

            denom = a_sq + b_sq - dot_prod
            tanimoto = dot_prod / (denom + 1e-6)
            self.log(
                f"{prefix}/tanimoto_sim",
                tanimoto.mean(),
                batch_size=bs_for_metrics,
                on_epoch=True,
                prog_bar=True,
            )

            # Loss (logits, continuous)
            fp_logits, _ = self.model(batch)
            loss_fp = self.fp_criterion(fp_logits, targets.float())
            self.log(
                f"{prefix}/loss_fp", loss_fp, batch_size=bs_for_metrics, on_epoch=True
            )

    def validation_step(self, batch, batch_idx):
        self._log_fp_metrics(batch, prefix="val")

    def on_validation_epoch_end(self):
        """Finalize source-owned train/validation metrics for reporting."""
        self._finalize_epoch_metrics()

    @torch.no_grad()
    def save_split_embeddings(
        self,
        dataloader,
        split_name: str,
        output_dir: Path,
        device: str,
        *,
        export_model=None,
        export_profile=None,
        expected_role_population=None,
    ) -> Path:
        """Write a bounded, per-spectrum Stage-1 cache.

        The selected model is evaluated one batch at a time and immediately
        released after an Arrow row group is written.  This deliberately uses
        the raw encoder and heads rather than ``forward`` because forward may
        pool repeated spectra by molecule.
        """
        import pyarrow as pa
        import pyarrow.parquet as pq
        import numpy as np
        from src.training.stage1_export import (
            build_stage1_export_profile,
            extract_spectrum_embeddings,
        )

        model = export_model if export_model is not None else self.model
        profile = export_profile or build_stage1_export_profile(model, self.training_config)
        model.eval()
        model.to(device)
        output_dir.mkdir(parents=True, exist_ok=True)
        out_path = output_dir / f"{split_name}_embeddings.parquet"
        columns = ["spectrum_id", "encoder_embedding"]
        columns.extend(name for _, name in profile.output_columns)
        columns.extend(name for _, name in profile.hidden_columns)
        dimensions = {"encoder_embedding": profile.encoder_dim}
        dimensions.update(dict(profile.output_dims))
        dimensions.update(dict(profile.hidden_dims))
        column_dims = {"encoder_embedding": profile.encoder_dim}
        column_dims.update({column: dict(profile.output_dims)[target] for target, column in profile.output_columns})
        column_dims.update({column: dict(profile.hidden_dims)[target] for target, column in profile.hidden_columns})
        arrow_schema = pa.schema(
            [pa.field("spectrum_id", pa.int64())]
            + [pa.field(name, pa.list_(pa.float32())) for name in columns[1:]]
        )
        writer = None
        total = 0
        emitted_ids = []
        try:
            writer = pq.ParquetWriter(out_path, arrow_schema)
            for batch in dataloader:
                batch = batch.to(device)
                ids = batch.spectrum_id.detach().to("cpu").numpy().astype(np.int64, copy=False)
                extracted = extract_spectrum_embeddings(model, batch, profile)
                if len(ids) != next(iter(extracted.values())).shape[0]:
                    raise ValueError(
                        f"Stage-1 export row mismatch for split={split_name!r}: "
                        f"ids={len(ids)}, vectors={next(iter(extracted.values())).shape[0]}."
                    )
                emitted_ids.extend(int(value) for value in ids)
                arrays = [pa.array(ids, type=pa.int64())]
                for name in columns[1:]:
                    values = extracted[name].detach().to("cpu").float().numpy()
                    expected_dim = column_dims[name]
                    if values.ndim != 2 or values.shape[1] != expected_dim:
                        raise ValueError(
                            f"Stage-1 export dimension mismatch: column={name!r}, "
                            f"expected={expected_dim}, actual_shape={values.shape}."
                        )
                    if not np.isfinite(values).all():
                        raise ValueError(
                            f"Stage-1 export produced non-finite values: split={split_name!r}, "
                            f"column={name!r}, rows={values.shape[0]}, dimension={values.shape[1]}."
                        )
                    arrays.append(pa.array(values.tolist(), type=pa.list_(pa.float32())))
                writer.write_table(pa.Table.from_arrays(arrays, schema=arrow_schema))
                total += len(ids)
                del batch, extracted, arrays
        except Exception:
            if out_path.exists():
                out_path.unlink()
            raise
        finally:
            if writer is not None:
                writer.close()
            model.to("cpu")
        if expected_role_population is not None:
            from src.training.cv_artifacts import ordered_id_digest
            expected_count = int(expected_role_population["survivor_count"])
            expected_digest = str(expected_role_population["survivor_ordered_id_digest"])
            actual_digest = ordered_id_digest(emitted_ids)
            if total != expected_count or actual_digest != expected_digest:
                raise ValueError(
                    f"Stage-1 export population mismatch: split={split_name!r}, "
                    f"expected_count={expected_count}, actual_count={total}, "
                    f"expected_digest={expected_digest!r}, actual_digest={actual_digest!r}."
                )
        print(
            f"[Stage1LitModule] Saved {split_name} embeddings to {out_path} "
            f"(n={total}, profile={profile.profile_hash})"
        )
        return out_path

    def test_step(self, batch, batch_idx):
        self._log_fp_metrics(batch, prefix=self.eval_prefix)
