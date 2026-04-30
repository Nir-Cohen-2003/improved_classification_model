import logging
import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from typing import Optional, Tuple, List, Dict, Union
from torch_geometric.data import Data

from ..configs import PretrainEncoderTrainingConfig, PretrainEncoderConfig, EncoderPretrainDataConfig
from .trainer import AsymmetricLoss

logger = logging.getLogger(__name__)
from ..model.stage1_model import SpectralFingerprintRegressor
from ..data.augmentation import SpectralAugmenter

class CosineLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        cos_sim = F.cosine_similarity(probs, targets.float(), dim=1)
        return (1.0 - cos_sim).mean()

class TanimotoLoss(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Expected logits, convert to probabilities
        probs = torch.sigmoid(logits)
        
        # Tanimoto Similarity (Continuous)
        dot_prod = (probs * targets).sum(dim=1)
        a_sq = (probs * probs).sum(dim=1)
        b_sq = (targets * targets).sum(dim=1)
        
        denom = a_sq + b_sq - dot_prod
        tanimoto = dot_prod / (denom + 1e-6)
        
        return (1.0 - tanimoto).mean()

class BarlowTwinsLoss(nn.Module):
    def __init__(self, lambda_coeff: float = 0.005):
        super().__init__()
        self.lambda_coeff = lambda_coeff

    def forward(self, z1: torch.Tensor, z2: torch.Tensor) -> torch.Tensor:
        # z1, z2: [batch_size, feature_dim]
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

    def _create_augmentation_pairs(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Creates mask where (i, i+B) and (i+B, i) are positive."""
        mask = torch.zeros(2 * batch_size, 2 * batch_size, device=device)
        for i in range(batch_size):
            mask[i, i + batch_size] = 1
            mask[i + batch_size, i] = 1
        return mask

    def _create_same_molecule_pairs(self, mol_labels: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
        """Creates mask where same-molecule pairs are positive."""
        labels = mol_labels.view(-1, 1) == mol_labels.view(1, -1)
        full_labels = labels.repeat(2, 2).float()
        full_labels = full_labels - torch.eye(2 * batch_size, device=device)
        return full_labels

    def _create_both_pairs(self, mol_labels: torch.Tensor, batch_size: int, device: torch.device) -> torch.Tensor:
        """Creates mask including both augmentation and same-molecule pairs."""
        aug_mask = self._create_augmentation_pairs(batch_size, device)
        mol_mask = self._create_same_molecule_pairs(mol_labels, batch_size, device)
        return torch.clamp(aug_mask + mol_mask, 0, 1)

    def forward(self, z1: torch.Tensor, z2: torch.Tensor, mol_labels: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        z1: representations of view 1 (original)
        z2: representations of view 2 (augmented)
        mol_labels: [batch_size] - if provided, use supervised contrastive loss (isomers/same molecule)
        """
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
                raise ValueError("mol_labels required for 'same_molecule' positive_mode")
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
        mask_pos_pairs_sum = torch.where(mask_pos_pairs_sum > 0, mask_pos_pairs_sum, torch.ones_like(mask_pos_pairs_sum))
        
        mean_log_prob_pos = (pos_mask * log_prob).sum(dim=1) / mask_pos_pairs_sum
        
        # Loss
        loss = -mean_log_prob_pos.mean()
        return loss


class Stage1LitModule(L.LightningModule):
    ssl_criterion: Optional[Union[BarlowTwinsLoss, NTXentLoss]]
    fp_criterion: Union[TanimotoLoss, CosineLoss, nn.BCEWithLogitsLoss]
    augmenter: Optional[SpectralAugmenter]
    
    def __init__(
        self,
        model_config: PretrainEncoderConfig,
        training_config: PretrainEncoderTrainingConfig,
        data_config: EncoderPretrainDataConfig,
        norm_vec_formula_elements: torch.Tensor,
        max_dbe_val: torch.Tensor,
        fingerprint_dim: int = 2048,
        model: Optional[SpectralFingerprintRegressor] = None,
    ):
        super().__init__()
        self.save_hyperparameters(ignore=['norm_vec_formula_elements', 'max_dbe_val'])
        
        self.model_config = model_config
        self.training_config = training_config
        self.data_config = data_config
        
        # Determine if SSL should be used
        self.use_ssl = training_config.use_ssl and training_config.ssl_weight > 0
        self.ssl_method = training_config.ssl_method
        
        # Log if using Barlow Twins with exclusive batches (automatically enabled for Barlow Twins)
        if self.ssl_method == "barlow_twins":
            print("[Stage1LitModule] Barlow Twins SSL method detected - molecule-exclusive batches will be used")
        
        if model is None:
            self.model = SpectralFingerprintRegressor(
                config=model_config,
                norm_vec_formula_elements=norm_vec_formula_elements,
                max_dbe_val=max_dbe_val,
                fingerprint_dim=fingerprint_dim,
                projection_dim=model_config.projection_dim,
                use_projection_head=self.use_ssl,
            )
        else:
            self.model = model
        
        if self.use_ssl:
            # Only create augmenter if SSL is enabled
            self.augmenter = SpectralAugmenter(
                prob=training_config.aug_prob,
                noise_std=training_config.aug_noise_std,
                intensity_idx=data_config.formula_length + 1 # Assuming dbe is after formula
            )
            
            # Only create SSL criterion if SSL is enabled
            if self.ssl_method == "barlow_twins":
                self.ssl_criterion = BarlowTwinsLoss()
            else:
                self.ssl_criterion = NTXentLoss(
                    temperature=training_config.temperature,
                    positive_mode=training_config.positive_mode
                )
        else:
            self.augmenter = None
            self.ssl_criterion = None
            print("[Stage1LitModule] SSL disabled: skipping projection head, augmenter, and SSL loss")
            
        # Loss for fingerprint
        # Using MSE or BCEWithLogits. If fingerprints are bits, BCEWithLogits is good.
        # If fingerprints are counts or similar, MSE.
        # RDKit fingerprints are usually bit vectors.
        loss_type = training_config.fingerprint_loss_type
        if loss_type == 'tanimoto':
            self.fp_criterion = TanimotoLoss()
        elif loss_type == 'cosine':
            self.fp_criterion = CosineLoss()
        elif loss_type == 'asl':
            self.fp_criterion = AsymmetricLoss(
                gamma_neg=training_config.asl_gamma_neg,
                gamma_pos=training_config.asl_gamma_pos,
                clip=training_config.asl_clip,
                pos_penalty=training_config.asl_pos_penalty,
            )
        else:
            self.fp_criterion = nn.BCEWithLogitsLoss() 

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
            optimizer = torch.optim.SGD(self.parameters(), lr=lr, momentum=cfg.momentum, weight_decay=wd)
        else:
            raise ValueError(
                f"Unsupported optimizer '{cfg.optimizer}' in Stage 1 training config. "
                f"Supported optimizers: adam, adamw, sgd."
            )
        
        if cfg.scheduler:
             scheduler_cls = getattr(torch.optim.lr_scheduler, cfg.scheduler)
             scheduler = scheduler_cls(optimizer) # Add args if needed
             return [optimizer], [scheduler]
             
        return optimizer

    def training_step(self, batch, batch_idx):
        total_loss = 0.0
        
        if self.use_ssl:
            # 1. Augmentation View
            # Clone batch for augmentation
            # We need to deep copy the Data object to avoid modifying the original in place if we want it for View 1?
            # Data object structure: x, edge_index, etc.
            # We only modify x.
            
            # View 1: Original
            # View 2: Augmented
            
            batch_aug = batch.clone()
            if self.augmenter is None:
                raise RuntimeError(
                    "Augmenter is required for SSL but was not initialized. "
                    f"use_ssl={self.use_ssl}, ssl_method={self.ssl_method}"
                )
            batch_aug.x = self.augmenter(batch_aug.x, formula_length=self.data_config.formula_length)
            
            # Forward View 1
            fp_pred_1, proj_1 = self.model(batch)
            
            # Forward View 2
            fp_pred_2, proj_2 = self.model(batch_aug)
            
            # --- SSL Loss ---
            if self.training_config.ssl_weight > 0 and self.current_epoch >= self.training_config.ssl_start_epoch:
                if self.ssl_criterion is None:
                    raise RuntimeError(
                        "SSL criterion is required when ssl_weight > 0. "
                        f"ssl_method={self.ssl_method}, ssl_weight={self.training_config.ssl_weight}"
                    )
                if self.ssl_method == "barlow_twins":
                    loss_ssl = self.ssl_criterion(proj_1, proj_2)
                else:  # contrastive
                    # Use mol_label for SupCon if available
                    mol_labels = batch.mol_label
                    loss_ssl = self.ssl_criterion(proj_1, proj_2, mol_labels=mol_labels)
                    
                self.log("train/loss_ssl", loss_ssl, batch_size=batch.num_graphs, on_step=True, on_epoch=True, prog_bar=True)
                total_loss += self.training_config.ssl_weight * loss_ssl
        else:
            # Just single forward pass for fingerprint prediction
            fp_pred_1, _ = self.model(batch)

        # --- Fingerprint Loss ---
        if self.training_config.fingerprint_weight > 0:
            # batch.y might be the class label (amphetamine), we need the fingerprint.
            # Check where fingerprint is stored.
            # Plan says: "Ensure `mol_annotation="fingerprint"` logic ... works".
            # If mol_annotation="fingerprint", then batch.y should be the fingerprint?
            # Or is it a separate attribute?
            # Standard GNN datasets usually put target in y.
            
            targets = batch.y
            
            # Check dimensions
            # fp_pred: [B, fp_dim]
            # targets: [B, fp_dim] ?
            
            if targets is not None and targets.shape == fp_pred_1.shape:
                loss_fp = self.fp_criterion(fp_pred_1, targets.float())
                self.log("train/loss_fp", loss_fp, batch_size=batch.num_graphs, on_step=True, on_epoch=True, prog_bar=True)
                total_loss += self.training_config.fingerprint_weight * loss_fp
            else:
                # If targets don't match (e.g. classification target vs fp prediction), warn or skip?
                # Assuming batch.y is the fingerprint if we are in Pretraining mode
                logger.warning(
                    f"Skipping fingerprint loss: shape mismatch. "
                    f"targets shape: {targets.shape if targets is not None else 'None'}, "
                    f"fp_pred_1 shape: {fp_pred_1.shape}"
                )

        self.log("train/loss", total_loss, batch_size=batch.num_graphs, on_step=True, on_epoch=True)
        return total_loss

    def validation_step(self, batch, batch_idx):
        # Use predict() for inference (applies sigmoid)
        fp_probs = self.model.predict(batch)
        targets = batch.y
        
        if targets is not None and targets.shape == fp_probs.shape:
            # Cosine Similarity
            cos_sim = F.cosine_similarity(fp_probs, targets.float(), dim=1).mean()
            self.log("val/cosine_sim", cos_sim, batch_size=batch.num_graphs, on_epoch=True)
            
            # Tanimoto Similarity (Continuous)
            # T(A, B) = (A . B) / (|A|^2 + |B|^2 - A . B)
            dot_prod = (fp_probs * targets).sum(dim=1)
            a_sq = (fp_probs * fp_probs).sum(dim=1)
            b_sq = (targets * targets).sum(dim=1)
            
            denom = a_sq + b_sq - dot_prod
            tanimoto = dot_prod / (denom + 1e-6)
            self.log("val/tanimoto_sim", tanimoto.mean(), batch_size=batch.num_graphs, on_epoch=True, prog_bar=True)
            
            # Loss - get logits from forward for BCEWithLogitsLoss
            fp_logits, _ = self.model(batch)
            loss_fp = self.fp_criterion(fp_logits, targets.float())
            self.log("val/loss_fp", loss_fp, batch_size=batch.num_graphs, on_epoch=True)

    def test_step(self, batch, batch_idx):
        # Use predict() for inference (applies sigmoid)
        fp_probs = self.model.predict(batch)
        targets = batch.y
        
        if targets is not None and targets.shape == fp_probs.shape:
            # Cosine Similarity
            cos_sim = F.cosine_similarity(fp_probs, targets.float(), dim=1).mean()
            self.log("test/cosine_sim", cos_sim, batch_size=batch.num_graphs, on_epoch=True)
            
            # Tanimoto Similarity (Continuous)
            dot_prod = (fp_probs * targets).sum(dim=1)
            a_sq = (fp_probs * fp_probs).sum(dim=1)
            b_sq = (targets * targets).sum(dim=1)
            
            denom = a_sq + b_sq - dot_prod
            tanimoto = dot_prod / (denom + 1e-6)
            self.log("test/tanimoto_sim", tanimoto.mean(), batch_size=batch.num_graphs, on_epoch=True, prog_bar=True)
            
            # Loss - get logits from forward for BCEWithLogitsLoss
            fp_logits, _ = self.model(batch)
            loss_fp = self.fp_criterion(fp_logits, targets.float())
            self.log("test/loss_fp", loss_fp, batch_size=batch.num_graphs, on_epoch=True)
