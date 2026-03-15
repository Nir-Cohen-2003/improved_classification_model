"""
Loss functions for Stage 1 pretraining.
Includes SSL losses (Barlow Twins, NT-Xent) and fingerprint losses (Cosine, Tanimoto).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class CosineLoss(nn.Module):
    """Cosine similarity loss for fingerprint prediction."""
    
    def __init__(self, apply_sigmoid: bool = True):
        super().__init__()
        self.apply_sigmoid = apply_sigmoid

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        preds = torch.sigmoid(logits) if self.apply_sigmoid else logits
        cos_sim = F.cosine_similarity(preds, targets.float(), dim=1)
        return (1.0 - cos_sim).mean()


class TanimotoLoss(nn.Module):
    """Tanimoto similarity loss for fingerprint prediction."""
    
    def __init__(self, apply_sigmoid: bool = True):
        super().__init__()
        self.apply_sigmoid = apply_sigmoid

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Expected logits, convert to probabilities
        probs = torch.sigmoid(logits) if self.apply_sigmoid else logits
        
        # Tanimoto Similarity (Continuous)
        dot_prod = (probs * targets).sum(dim=1)
        a_sq = (probs * probs).sum(dim=1)
        b_sq = (targets * targets).sum(dim=1)
        
        denom = a_sq + b_sq - dot_prod
        tanimoto = dot_prod / (denom + 1e-6)
        
        return (1.0 - tanimoto).mean()


def off_diagonal(x):
    """Return a flattened view of the off-diagonal elements of a square matrix."""
    n, m = x.shape
    assert n == m
    return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


class BarlowTwinsLoss(nn.Module):
    """Barlow Twins self-supervised learning loss."""
    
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


class NTXentLoss(nn.Module):
    """NT-Xent (Normalized Temperature-scaled Cross Entropy) loss for contrastive learning."""
    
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
