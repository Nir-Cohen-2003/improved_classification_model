"""
Tests for _compute_loss masking in GNNLitModule.

Exercises the formula-mask / AsymmetricLoss integration added in
approved-plan.md Phase 2.  All tests call ``_compute_loss()`` directly
with constructed tensors so they do not require a Lightning ``Trainer``
or a real spectrometric dataset.

Run with pytest:
    pixi run python -m pytest tests/test_trainer.py -v
"""

from __future__ import annotations

from types import SimpleNamespace
import torch
import torch.nn as nn
import pytest

from src.configs import FinetuneTrainingConfig
from src.training.trainer import GNNLitModule


# =========================================================================
# Helpers
# =========================================================================


class _DummyModel(nn.Module):
    """Minimal model that returns predefined logits from a buffer.

    ``GNNLitModule`` stores the model but only accesses
    ``model.config.classifier.pooling_strategy`` and ``model()`` during
    ``training_step`` — never during ``_compute_loss``.  This dummy satisfies
    the attribute access pattern with a null pooling config.
    """

    def __init__(self, num_classes: int):
        super().__init__()
        self.config = SimpleNamespace(
            classifier=SimpleNamespace(pooling_strategy=None),
        )
        self.num_targets = num_classes

    def forward(self, batch):
        raise NotImplementedError("_compute_loss tests do not call model.forward()")


def _make_module(
    *,
    use_asl: bool = True,
    use_formula_to_mask_loss: bool = True,
    asl_gamma_neg: float = 4.0,
    asl_gamma_pos: float = 0.0,
    asl_clip: float = 0.05,
    fbeta_beta: float = 4.0,
    num_classes: int = 5,
) -> GNNLitModule:
    """Build a GNNLitModule with the given loss-related config flags.

    ``flat_classes`` is set so that ``is_multilabel = True`` and the ASL/BCE
    multilabel loss path is activated.
    """
    config = FinetuneTrainingConfig(
        use_asl=use_asl,
        use_formula_to_mask_loss=use_formula_to_mask_loss,
        asl_gamma_neg=asl_gamma_neg,
        asl_gamma_pos=asl_gamma_pos,
        asl_clip=asl_clip,
        fbeta_beta=fbeta_beta,
        false_negative_penalty_factor=1.0,
        positive_threshold=0.5,
    )
    model = _DummyModel(num_classes)
    flat_classes = [f"class_{i}" for i in range(num_classes)]
    module = GNNLitModule(
        model=model,
        training_config=config,
        flat_classes=flat_classes,
        batch_size=4,
    )
    # Force loss re-creation on first _get_loss() call.
    module.loss_fn = None
    return module


def _independent_asl_map(
    logits: torch.Tensor,
    targets: torch.Tensor,
    gamma_neg: float = 4.0,
    gamma_pos: float = 0.0,
    clip: float = 0.05,
    eps: float = 1e-8,
    pos_penalty: float = 1.0,
) -> torch.Tensor:
    """Compute the elementwise ASL map independently (no reduction)."""
    logits = logits.float()
    targets = targets.float()
    xs_pos = torch.sigmoid(logits)
    xs_neg = 1.0 - xs_pos

    los_pos = targets * torch.log(xs_pos.clamp(min=eps)) * pos_penalty
    los_neg = (1 - targets) * torch.log(xs_neg.clamp(min=eps))
    loss = los_pos + los_neg

    if clip > 0:
        xs_neg = (xs_neg + clip).clamp(max=1.0)
    pt0 = xs_pos * targets
    pt1 = xs_neg * (1 - targets)
    pt = pt0 + pt1
    one_sided_gamma = gamma_pos * targets + gamma_neg * (1 - targets)
    one_sided_w = torch.pow(1.0 - pt, one_sided_gamma)
    loss *= one_sided_w
    asl_map = -loss  # [B, C]

    return asl_map


# =========================================================================
# Tests: ASL + mixed mask
# =========================================================================


class TestASLWithMixedMask:
    """ASL + active formula mask with mixed zero/one entries."""

    B, C = 4, 5

    @pytest.fixture(autouse=True)
    def _setup(self):
        torch.manual_seed(42)
        self.logits = torch.randn(self.B, self.C, requires_grad=True)
        self.targets = torch.randint(0, 2, (self.B, self.C)).float()
        # First sample: all valid (ones). Second: half valid, all zeros invalid.
        # Third: all invalid. Fourth: all valid.
        self.mask = torch.ones(self.B, self.C)
        self.mask[0, :] = 1.0  # all valid
        self.mask[1, 2:] = 0.0  # last 3 cols masked
        self.mask[2, :] = 0.0  # all masked
        self.mask[3, :] = 1.0  # all valid
        self.module = _make_module(
            use_asl=True,
            use_formula_to_mask_loss=True,
        )

    def test_asl_masked_mean_matches_independent(self):
        """Masked ASL mean equals independent elementwise ASL map * mask / mask.sum()."""
        module_loss = self.module._compute_loss(
            self.logits, self.targets, possible_targets=self.mask
        )

        # Independent ASL map (unreduced)
        asl_map = _independent_asl_map(self.logits, self.targets)
        # Apply same mask arithmetic
        masked_map = asl_map * self.mask
        valid_count = self.mask.sum()
        expected_loss = masked_map.sum() / valid_count

        torch.testing.assert_close(module_loss, expected_loss)

    def test_asl_masked_gradient_is_finite(self):
        """Backward through masked ASL produces finite gradients on logits."""
        loss = self.module._compute_loss(
            self.logits, self.targets, possible_targets=self.mask
        )
        loss.backward()
        assert self.logits.grad is not None, "Gradients must not be None"
        assert torch.isfinite(self.logits.grad).all(), (
            f"Gradients must be finite, got: {self.logits.grad}"
        )


# =========================================================================
# Tests: ASL + all-zero mask
# =========================================================================


class TestASLWithZeroMask:
    """All-zero mask returns a finite, graph-connected zero loss."""

    B, C = 4, 5

    @pytest.fixture(autouse=True)
    def _setup(self):
        torch.manual_seed(42)
        self.logits = torch.randn(self.B, self.C, requires_grad=True)
        self.targets = torch.randint(0, 2, (self.B, self.C)).float()
        self.mask = torch.zeros(self.B, self.C)
        self.module = _make_module(
            use_asl=True,
            use_formula_to_mask_loss=True,
        )

    def test_zero_mask_returns_zero(self):
        """All-zero mask gives a zero loss tensor (graph-connected)."""
        loss = self.module._compute_loss(
            self.logits, self.targets, possible_targets=self.mask
        )
        torch.testing.assert_close(loss, torch.tensor(0.0))

    def test_zero_mask_gradient_is_finite(self):
        """Backward through zero-masked loss produces finite gradients."""
        loss = self.module._compute_loss(
            self.logits, self.targets, possible_targets=self.mask
        )
        loss.backward()
        assert self.logits.grad is not None, "Gradients must not be None"
        assert torch.isfinite(self.logits.grad).all(), (
            f"Gradients must be finite, got: {self.logits.grad}"
        )


# =========================================================================
# Tests: ASL toggle off (use_formula_to_mask_loss=False)
# =========================================================================


class TestASLToggleOff:
    """ASL with toggle off retains mean reduction even when mask is supplied."""

    B, C = 4, 5

    @pytest.fixture(autouse=True)
    def _setup(self):
        torch.manual_seed(42)
        self.logits = torch.randn(self.B, self.C, requires_grad=True)
        self.targets = torch.randint(0, 2, (self.B, self.C)).float()
        self.mask = torch.ones(self.B, self.C)
        self.mask[2, :] = 0.0  # third sample masked
        # Toggle off -> ASL built with reduction="mean" (legacy)
        self.module = _make_module(
            use_asl=True,
            use_formula_to_mask_loss=False,
        )

    def test_toggle_off_uses_mean_even_with_mask(self):
        """When toggle is off, _compute_loss returns mean-reduced loss regardless of mask."""
        loss_with_mask = self.module._compute_loss(
            self.logits, self.targets, possible_targets=self.mask
        )
        loss_no_mask = self.module._compute_loss(
            self.logits, self.targets, possible_targets=None
        )
        # Both should be the ASL mean (toggle off ignores mask)
        torch.testing.assert_close(loss_with_mask, loss_no_mask)

    def test_toggle_off_loss_is_scalar(self):
        """Toggle-off loss is a scalar (mean-reduced)."""
        loss = self.module._compute_loss(
            self.logits, self.targets, possible_targets=self.mask
        )
        assert loss.ndim == 0, f"Expected scalar loss, got shape {loss.shape}"


# =========================================================================
# Tests: BCE with active masking
# =========================================================================


class TestBCEWithActiveMask:
    """BCEWithLogitsLoss with active formula mask retains masked-mean semantics."""

    B, C = 4, 5

    @pytest.fixture(autouse=True)
    def _setup(self):
        torch.manual_seed(42)
        self.logits = torch.randn(self.B, self.C, requires_grad=True)
        self.targets = torch.randint(0, 2, (self.B, self.C)).float()
        self.mask = torch.ones(self.B, self.C)
        self.mask[1, 2:] = 0.0
        self.mask[2, :] = 0.0
        self.module = _make_module(
            use_asl=False,  # BCE path
            use_formula_to_mask_loss=True,
        )

    def test_bce_masked_matches_independent(self):
        """Masked BCE equals independent BCE elementwise map * mask / mask.sum()."""
        module_loss = self.module._compute_loss(
            self.logits, self.targets, possible_targets=self.mask
        )

        # BCE elementwise (reduction="none") using the module's own loss
        loss_fn = self.module._get_loss()  # nn.BCEWithLogitsLoss(reduction="none")
        bce_map = loss_fn(self.logits, self.targets.float())
        masked_map = bce_map * self.mask
        valid_count = self.mask.sum()
        expected_loss = masked_map.sum() / valid_count

        torch.testing.assert_close(module_loss, expected_loss)

    def test_bce_masked_gradient_is_finite(self):
        """Backward through masked BCE produces finite gradients."""
        loss = self.module._compute_loss(
            self.logits, self.targets, possible_targets=self.mask
        )
        loss.backward()
        assert self.logits.grad is not None, "Gradients must not be None"
        assert torch.isfinite(self.logits.grad).all(), (
            f"Gradients must be finite, got: {self.logits.grad}"
        )



