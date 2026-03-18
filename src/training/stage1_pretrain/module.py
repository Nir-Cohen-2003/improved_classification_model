"""
Lightning module for Stage 1: Pretrain
"""

import torch
import torch.nn as nn
import lightning as L
from typing import Optional

from ...configs.definitions import (
    PretrainEncoderTrainingConfig,
    PretrainEncoderConfig,
    EncoderPretrainDataConfig,
)
from ...model.stage1_model import SpectralFingerprintRegressor
from ...data.augmentation import SpectralAugmenter
from .losses import BarlowTwinsLoss, NTXentLoss, CosineLoss, TanimotoLoss


class Stage1LitModule(L.LightningModule):
    """
    Lightning module for Stage 1 pretraining.
    
    Trains encoder on spectra → fingerprints/embeddings.
    Supports optional SSL (Barlow Twins or Contrastive) for representation learning.
    """
    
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
        
        # Log if using Barlow Twins with exclusive batches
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
                apply_sigmoid=(getattr(training_config, 'train_annotation', 'fingerprint') == 'fingerprint')
            )
        else:
            self.model = model
        
        if self.use_ssl:
            # Only create augmenter if SSL is enabled
            self.augmenter = SpectralAugmenter(
                prob=training_config.aug_prob,
                noise_std=training_config.aug_noise_std,
                intensity_idx=data_config.formula_length + 1
            )
            
            # Only create SSL criterion if SSL is enabled
            if self.ssl_method == "barlow_twins":
                self.ssl_criterion = BarlowTwinsLoss()
            else:
                self.ssl_criterion = NTXentLoss(
                    temperature=training_config.temperature,
                    positive_mode=getattr(training_config, 'positive_mode', 'both')
                )
        else:
            self.augmenter = None
            self.ssl_criterion = None
            print("[Stage1LitModule] SSL disabled: skipping projection head, augmenter, and SSL loss")
            
        # Loss for fingerprint
        self.apply_sigmoid = getattr(training_config, 'train_annotation', 'fingerprint') == 'fingerprint'
        loss_type = getattr(training_config, 'fingerprint_loss_type', 'bce')
        if loss_type == 'tanimoto':
            self.fp_criterion = TanimotoLoss(apply_sigmoid=self.apply_sigmoid)
        elif loss_type == 'cosine':
            self.fp_criterion = CosineLoss(apply_sigmoid=self.apply_sigmoid)
        elif loss_type == 'mse':
            self.fp_criterion = nn.MSELoss()
        else:
            self.fp_criterion = nn.BCEWithLogitsLoss() if self.apply_sigmoid else nn.MSELoss() 

    def configure_optimizers(self):
        optimizer_cls = getattr(torch.optim, self.training_config.optimizer.capitalize())
        optimizer = optimizer_cls(self.parameters(), lr=self.training_config.lr)
        
        if self.training_config.scheduler:
             scheduler_cls = getattr(torch.optim.lr_scheduler, self.training_config.scheduler)
             scheduler = scheduler_cls(optimizer)
             return [optimizer], [scheduler]
             
        return optimizer

    def training_step(self, batch, batch_idx):
        total_loss = 0.0
        
        if self.use_ssl:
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
                    mol_labels = getattr(batch, "mol_label", None)
                    loss_ssl = self.ssl_criterion(proj_1, proj_2, mol_labels=mol_labels)
                    
                self.log("train/loss_ssl", loss_ssl, batch_size=batch.num_graphs, on_step=True, on_epoch=True, prog_bar=True)
                total_loss += self.training_config.ssl_weight * loss_ssl
        else:
            # Just single forward pass for fingerprint prediction
            fp_pred_1, _ = self.model(batch)

        # --- Fingerprint Loss ---
        if self.training_config.fingerprint_weight > 0:
            targets = batch.y
            
            if targets is not None and targets.shape == fp_pred_1.shape:
                loss_fp = self.fp_criterion(fp_pred_1, targets.float())
                self.log("train/loss_fp", loss_fp, batch_size=batch.num_graphs, on_step=True, on_epoch=True, prog_bar=True)
                total_loss += self.training_config.fingerprint_weight * loss_fp

        self.log("train/loss", total_loss, batch_size=batch.num_graphs, on_step=True, on_epoch=True)
        return total_loss

    def validation_step(self, batch, batch_idx):
        # Use predict() for inference (applies sigmoid)
        fp_probs = self.model.predict(batch)
        targets = batch.y
        
        if targets is not None and targets.shape == fp_probs.shape:
            # Cosine Similarity
            import torch.nn.functional as F
            cos_sim = F.cosine_similarity(fp_probs, targets.float(), dim=1).mean()
            
            if getattr(self.training_config, 'train_annotation', None) == 'fingerprint':
                # Tanimoto Similarity (Continuous)
                dot_prod = (fp_probs * targets).sum(dim=1)
                a_sq = (fp_probs * fp_probs).sum(dim=1)
                b_sq = (targets * targets).sum(dim=1)
                
                denom = a_sq + b_sq - dot_prod
                tanimoto = dot_prod / (denom + 1e-6)
                
                self.log("val/cosine_sim", cos_sim, batch_size=batch.num_graphs, on_epoch=True)
                self.log("val/tanimoto_sim", tanimoto.mean(), batch_size=batch.num_graphs, on_epoch=True, prog_bar=True)
            else:
                self.log("val/cosine_sim", cos_sim, batch_size=batch.num_graphs, on_epoch=True, prog_bar=True)
            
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
            import torch.nn.functional as F
            cos_sim = F.cosine_similarity(fp_probs, targets.float(), dim=1).mean()
            
            if getattr(self.training_config, 'train_annotation', None) == 'fingerprint':
                # Tanimoto Similarity (Continuous)
                dot_prod = (fp_probs * targets).sum(dim=1)
                a_sq = (fp_probs * fp_probs).sum(dim=1)
                b_sq = (targets * targets).sum(dim=1)
                
                denom = a_sq + b_sq - dot_prod
                tanimoto = dot_prod / (denom + 1e-6)
                
                self.log("test/cosine_sim", cos_sim, batch_size=batch.num_graphs, on_epoch=True)
                self.log("test/tanimoto_sim", tanimoto.mean(), batch_size=batch.num_graphs, on_epoch=True, prog_bar=True)
            else:
                self.log("test/cosine_sim", cos_sim, batch_size=batch.num_graphs, on_epoch=True, prog_bar=True)
            
            # Loss - get logits from forward for BCEWithLogitsLoss
            fp_logits, _ = self.model(batch)
            loss_fp = self.fp_criterion(fp_logits, targets.float())
            self.log("test/loss_fp", loss_fp, batch_size=batch.num_graphs, on_epoch=True)
