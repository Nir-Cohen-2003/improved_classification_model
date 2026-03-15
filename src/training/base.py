"""
Shared base components for training pipeline.
Contains losses, metrics utilities, and common functionality.
"""

import torch
import torch.nn as nn


class FocalLoss(nn.Module):
    """
    Focal Loss for hard example mining with per-sample focusing.

    This implementation focuses on samples where the model is confident but wrong
    (hard negatives/positives), helping to reduce false positives while maintaining recall.

    The loss applies (1 - p_max)^gamma weighting to each sample based on the
    maximum predicted probability, down-weighting easy examples and focusing on hard ones.
    """

    def __init__(
        self,
        alpha: torch.Tensor | None = None,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction
        if alpha is not None:
            self.register_buffer("alpha", alpha.float())
        else:
            self.alpha = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Compute focal loss with per-sample hard example mining.

        Args:
            logits: [batch_size, num_classes] raw model outputs
            targets: [batch_size] class indices or [batch_size, num_classes] one-hot

        Returns:
            Scalar loss value
        """
        # Convert targets to class indices if one-hot encoded
        if targets.dim() > 1 and targets.size(1) > 1:
            targets = targets.argmax(dim=1)
        else:
            targets = targets.view(-1).long()

        # Compute log probabilities for numerical stability
        log_probs = torch.log_softmax(logits, dim=1)
        probs = torch.exp(log_probs)

        # Get probabilities of true classes
        batch_size = logits.size(0)
        p_t = probs[torch.arange(batch_size), targets]
        log_p_t = log_probs[torch.arange(batch_size), targets]

        # Per-sample focal weight: (1 - p_t)^gamma
        # This down-weights easy examples (high p_t) and focuses on hard ones (low p_t)
        focal_weight = torch.pow(1.0 - p_t, self.gamma)

        # Apply class weights (alpha) if provided for false negative penalty
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            focal_loss = -alpha_t * focal_weight * log_p_t
        else:
            focal_loss = -focal_weight * log_p_t

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        else:
            return focal_loss


def compute_class_weight_from_labels(labels: torch.Tensor, false_negative_penalty: float = 1.0) -> torch.Tensor:
    """
    Compute class weights from label distribution.
    
    Args:
        labels: [N, num_classes] binary label tensor (one-hot or multi-label)
        false_negative_penalty: Multiplier for positive class weights
        
    Returns:
        Class weights tensor
    """
    if labels.dim() == 1:
        # Single-label: convert to one-hot
        num_classes = int(labels.max().item()) + 1
        one_hot = torch.zeros(len(labels), num_classes, dtype=torch.float32)
        one_hot.scatter_(1, labels.unsqueeze(1).long(), 1.0)
        labels = one_hot
    
    # Count positives per class
    pos_counts = labels.sum(dim=0)
    neg_counts = len(labels) - pos_counts
    
    # Compute weights: inverse frequency with penalty
    weights = torch.ones(len(pos_counts), dtype=torch.float32)
    eps = 1e-6
    
    for c in range(len(pos_counts) - 1):  # All classes except last (negative)
        if pos_counts[c] <= 0:
            weights[c] = 10.0 * false_negative_penalty
        else:
            weights[c] = (neg_counts[c] / (pos_counts[c] + eps)) * false_negative_penalty
    
    # Last class (negative) gets weight 1.0
    weights[-1] = 1.0
    
    return weights
