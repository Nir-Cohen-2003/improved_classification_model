"""
Tests for loss functions in src/training/losses.py.

Exercises the ``reduction`` parameter on ``AsymmetricLoss`` to verify:
- shape contract for ``"none"`` vs ``"mean"``,
- numerical equivalence of ``none_result.mean()`` with ``mean`` reduction,
- invalid reduction rejection.

Run with pytest:
    pixi run python -m pytest tests/test_losses.py -v
"""

import torch
import pytest
from src.training.losses import AsymmetricLoss


class TestAsymmetricLossReduction:
    """Reduction contract for AsymmetricLoss (f-beta auxiliary term removed)."""

    def _make_inputs(self, B=4, C=5, seed=42):
        """Deterministic logits and binary targets."""
        torch.manual_seed(seed)
        logits = torch.randn(B, C)
        targets = torch.randint(0, 2, (B, C)).float()
        return logits, targets

    # ------------------------------------------------------------------
    # Shape assertions
    # ------------------------------------------------------------------

    def test_none_returns_bc_shape(self):
        """AsymmetricLoss(reduction='none') returns [B, C] elementwise map."""
        B, C = 4, 5
        logits, targets = self._make_inputs(B, C)
        loss_fn = AsymmetricLoss(reduction="none")
        loss = loss_fn(logits, targets)
        assert loss.shape == (B, C), (
            f"Expected ({B}, {C}) for reduction='none', got {loss.shape}"
        )

    def test_default_mean_is_scalar(self):
        """Default reduction='mean' returns a 0-d scalar tensor."""
        B, C = 4, 5
        logits, targets = self._make_inputs(B, C)
        loss_fn = AsymmetricLoss()  # default 'mean'
        loss = loss_fn(logits, targets)
        assert loss.ndim == 0, f"Expected scalar (ndim=0), got shape {loss.shape}"

    def test_explicit_mean_is_scalar(self):
        """Explicit reduction='mean' returns a 0-d scalar tensor."""
        B, C = 4, 5
        logits, targets = self._make_inputs(B, C)
        loss_fn = AsymmetricLoss(reduction="mean")
        loss = loss_fn(logits, targets)
        assert loss.ndim == 0, f"Expected scalar (ndim=0), got shape {loss.shape}"

    # ------------------------------------------------------------------
    # Numerical equivalence: none.mean() == mean()
    # ------------------------------------------------------------------

    def test_none_mean_equals_mean(self):
        """reduction='none'.mean() equals reduction='mean'."""
        B, C = 4, 5
        logits, targets = self._make_inputs(B, C)
        loss_none = AsymmetricLoss(reduction="none")
        loss_mean = AsymmetricLoss(reduction="mean")

        result_none = loss_none(logits, targets)
        result_mean = loss_mean(logits, targets)

        torch.testing.assert_close(
            result_none.mean(), result_mean,
            msg="none_result.mean() must equal mean_result",
        )

    # ------------------------------------------------------------------
    # Invalid reduction rejection
    # ------------------------------------------------------------------

    def test_invalid_reduction_raises(self):
        """Invalid reduction value raises ValueError with the supplied value and allowed modes."""
        with pytest.raises(ValueError) as excinfo:
            AsymmetricLoss(reduction="sum")
        msg = str(excinfo.value)
        assert "sum" in msg, f"Error should contain the invalid value 'sum', got: {msg}"
        assert "mean" in msg, f"Error should list 'mean' as allowed, got: {msg}"
        assert "none" in msg, f"Error should list 'none' as allowed, got: {msg}"

    def test_invalid_reduction_empty_string(self):
        """Empty string reduction is also rejected."""
        with pytest.raises(ValueError) as excinfo:
            AsymmetricLoss(reduction="")
        msg = str(excinfo.value)
        assert "mean" in msg and "none" in msg, (
            f"Error should list allowed modes, got: {msg}"
        )
