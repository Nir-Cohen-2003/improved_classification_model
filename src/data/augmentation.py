import torch
from typing import Optional

from .token_dataloader import TokenBatch


class SpectralAugmenter:
    """
    Augments spectral token batches for contrastive learning (Stage 1).

    Operates on the fragment ``cont`` tensor (DBE, intensity, m/z) and optionally
    drops fragment formula tokens. All operations respect the packed sequence
    boundary: ``position_ids > 0`` identifies fragment positions, so CLS tokens
    and padding (there is none in the packed representation) are never modified.
    The implementation is pure tensor operations and remains traceable under
    ``torch.compile``.
    """

    def __init__(
        self,
        prob: float = 0.5,
        noise_std: float = 0.01,
        formula_drop_prob: float = 0.0,
        intensity_noise_std: Optional[float] = None,
        mz_noise_std: Optional[float] = None,
    ):
        """
        Args:
            prob: Probability of applying any augmentation to a given batch.
            noise_std: Default Gaussian noise std for intensity (used when
                ``intensity_noise_std`` is not provided).
            formula_drop_prob: Probability of zeroing the formula vector of a
                fragment token.
            intensity_noise_std: Gaussian noise std for the intensity channel.
                Defaults to ``noise_std``.
            mz_noise_std: Gaussian noise std for the m/z channel.
                Defaults to ``noise_std``.
        """
        self.prob = prob
        self.noise_std = noise_std
        self.formula_drop_prob = formula_drop_prob
        self.intensity_noise_std = intensity_noise_std if intensity_noise_std is not None else noise_std
        self.mz_noise_std = mz_noise_std if mz_noise_std is not None else noise_std

    def __call__(self, batch: TokenBatch) -> TokenBatch:
        """
        Apply jitter to the intensity and m/z channels of ``batch.cont``.

        The input ``TokenBatch`` is cloned; fragment positions are identified by
        ``batch.position_ids > 0`` so CLS tokens are never modified.
        """
        if self.prob < 1.0 and torch.rand(1, device=batch.cont.device).item() > self.prob:
            return batch

        # Clone tensors we will modify
        cont = batch.cont.clone()
        formula = batch.formula.clone() if self.formula_drop_prob > 0 else batch.formula

        T_frag = cont.shape[0]
        T = formula.shape[0]
        device = cont.device

        assert cont.shape[-1] >= 3, f"cont must have at least 3 channels, got shape {cont.shape}"

        # cont contains only fragment positions; all are valid.
        # formula contains CLS tokens (position_ids == 0) which must stay unchanged.
        fragment_mask_formula = (batch.position_ids > 0).unsqueeze(-1).float()  # [T, 1]

        # Intensity is cont[..., 1]; m/z placeholder is cont[..., 2]
        if self.intensity_noise_std > 0:
            noise = torch.randn(T_frag, 1, device=device) * self.intensity_noise_std
            cont[..., 1:2] = torch.clamp(cont[..., 1:2] + noise, 0.0, 1.0)

        if self.mz_noise_std > 0:
            noise = torch.randn(T_frag, 1, device=device) * self.mz_noise_std
            cont[..., 2:3] = cont[..., 2:3] + noise

        if self.formula_drop_prob > 0:
            drop_mask = (
                torch.rand(T, 1, device=device) < self.formula_drop_prob
            ) & (batch.position_ids > 0).unsqueeze(-1)
            formula = torch.where(drop_mask, torch.zeros_like(formula), formula)

        return TokenBatch(
            formula=formula,
            cont=cont,
            cls_cont=batch.cls_cont,
            offsets=batch.offsets,
            position_ids=batch.position_ids,
            lengths=batch.lengths,
            spectrum_id=batch.spectrum_id,
            y=batch.y,
            possible_targets=batch.possible_targets,
        )
