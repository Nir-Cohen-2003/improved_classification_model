import torch
import torch.nn as nn


class AsymmetricLoss(nn.Module):
    """
    Asymmetric Loss for highly imbalanced multi-label classification.

    This loss uses decoupled focusing parameters (gamma_neg, gamma_pos) to
    aggressively down-weight easy negative samples while retaining gradient
    from positive samples. It also uses a probability margin (clip) to completely
    discard negative samples with predicted probability < clip.
    """

    def __init__(
        self,
        gamma_neg=4.0,
        gamma_pos=1.0,
        clip=0.05,
        eps=1e-8,
        pos_penalty=1.0,
        prediction_clip=0.0,
        reduction: str = "mean",
    ):
        super().__init__()
        if reduction not in ("mean", "none"):
            raise ValueError(
                f"Invalid reduction='{reduction}' for AsymmetricLoss. "
                f"Supported modes: 'mean', 'none'."
            )
        self.gamma_neg = gamma_neg
        self.gamma_pos = gamma_pos
        self.clip = clip
        self.eps = eps
        self.pos_penalty = pos_penalty
        self.prediction_clip = prediction_clip
        self.reduction = reduction

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Force fp32 for the whole loss: log/exp/pow near eps=1e-8 and
        # gamma powers are numerically unstable under bf16 autocast.
        with torch.autocast(device_type=logits.device.type, enabled=False):
            logits = logits.float()
            targets = targets.float()
            # Calculate probabilities
            xs_pos = torch.sigmoid(logits)
            xs_neg = 1.0 - xs_pos

            # Universal prediction clip: treat very low positive probabilities as 0
            if self.prediction_clip > 0:
                xs_pos = torch.where(
                    xs_pos < self.prediction_clip,
                    torch.zeros_like(xs_pos),
                    xs_pos,
                )
                xs_neg = 1.0 - xs_pos

            # Basic BCE computation
            los_pos = targets * torch.log(xs_pos.clamp(min=self.eps)) * self.pos_penalty
            los_neg = (1 - targets) * torch.log(xs_neg.clamp(min=self.eps))
            loss = los_pos + los_neg

            # Asymmetric Focusing with margin for negative classes
            if self.clip is not None and self.clip > 0:
                xs_neg = (xs_neg + self.clip).clamp(max=1.0)

            # PT represents the probability of correct prediction
            pt0 = xs_pos * targets
            pt1 = xs_neg * (1 - targets)
            pt = pt0 + pt1

            # Apply decoupled gammas
            one_sided_gamma = self.gamma_pos * targets + self.gamma_neg * (1 - targets)
            one_sided_w = torch.pow(1.0 - pt, one_sided_gamma)

            loss *= one_sided_w
            asl_map = -loss  # elementwise [B, C] signed ASL map

            if self.reduction == "none":
                # Unreduced: return per-element signed ASL map (no F-beta term).
                # The caller (e.g. finetuning with formula masking) handles
                # reduction and masking externally.
                return asl_map

            # Mean reduction of the elementwise ASL map.
            return asl_map.mean()
