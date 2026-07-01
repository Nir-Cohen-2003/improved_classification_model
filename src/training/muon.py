"""
Vendored single-device implementation of the Muon optimizer.

Reference:
    Keller Jordan, "Muon: An optimizer for hidden layers in neural networks."
    https://kellerjordan.github.io/posts/muon/
    https://github.com/KellerJordan/Muon

This module is self-contained and does not require any external ``muon`` package.
It provides a drop-in ``MuonWithAuxAdam`` optimizer that applies Muon to
multi-dimensional parameters (>=2D) and AdamW to scalar/vector/bias parameters.
"""

from __future__ import annotations

import torch


# Newton-Schulz quintic iteration coefficients chosen to maximize the slope at
# zero for fast convergence. These are fixed by the published algorithm.
_NS_A = 3.4445
_NS_B = -4.7750
_NS_C = 2.0315


def zeropower_via_newtonschulz5(
    G: torch.Tensor, steps: int = 5, eps: float = 1e-7
) -> torch.Tensor:
    """
    Orthogonalize ``G`` via a 5-step Newton-Schulz iteration.

    The iteration does not produce an exact orthogonal matrix; instead its
    singular values settle into a narrow range that is empirically equivalent
    to exact orthogonalization for neural network training.

    Args:
        G: Tensor with at least 2 dimensions. For conv filters the caller is
            expected to flatten to 2D first.
        steps: Number of Newton-Schulz iterations (default 5).
        eps: Small constant for numerical stability.

    Returns:
        Orthogonalized tensor with the same shape as ``G``.
    """
    if G.ndim < 2:
        raise ValueError(
            f"zeropower_via_newtonschulz5 requires ndim >= 2, got ndim={G.ndim} "
            f"with shape {G.shape}."
        )

    # Run the Newton-Schulz iteration in fp32.  The iteration computes
    # ``A = X @ X.mT`` and ``B = _NS_B * A + _NS_C * (A @ A)`` with coefficients
    # (_NS_A=3.44, _NS_B=-4.78, _NS_C=2.03); in bf16 a matrix whose singular
    # values drift slightly above 1 overflows to inf within the 5 steps,
    # producing inf updates that corrupt the master weights and surface as NaN
    # loss on the next forward pass.  fp32 keeps the iteration stable; the
    # speed cost is negligible for the small weight matrices in this model.
    X = G.to(dtype=torch.float32)

    # Work on the smaller of (rows, cols) for speed.
    transpose = X.size(-2) > X.size(-1)
    if transpose:
        X = X.mT

    X = X / (X.norm(dim=(-2, -1), keepdim=True) + eps)

    for _ in range(steps):
        A = X @ X.mT
        B = _NS_B * A + _NS_C * (A @ A)
        X = _NS_A * X + B @ X

    if transpose:
        X = X.mT
    return X


def _muon_update(
    grad: torch.Tensor,
    momentum_buf: torch.Tensor,
    beta: float,
    ns_steps: int,
    nesterov: bool,
) -> torch.Tensor:
    """
    Compute the Muon update direction for a single parameter tensor.

    Heavy-ball momentum is applied first, then the update is orthogonalized.
    Conv filters are flattened to 2D before orthogonalization and reshaped back.
    """
    momentum_buf.lerp_(grad, 1.0 - beta)
    update = grad.lerp(momentum_buf, beta) if nesterov else momentum_buf.clone()

    original_shape = update.shape
    if update.ndim == 4:
        update = update.view(len(update), -1)
    elif update.ndim > 2:
        # For higher-dimensional weights, flatten the trailing dims.
        update = update.view(update.size(0), -1)

    update = zeropower_via_newtonschulz5(update, steps=ns_steps)
    update = update * max(1.0, update.size(-2) / update.size(-1)) ** 0.5
    return update.view(original_shape)


class MuonWithAuxAdam(torch.optim.Optimizer):
    """
    Combined Muon + AdamW optimizer.

    Parameters with ``ndim >= 2`` are optimized with Muon; all other parameters
    (biases, normalization gains, embeddings when 1D, etc.) are optimized with
    AdamW. This matches the upstream recommendation that Muon should only be
    applied to hidden weight matrices.

    Args:
        param_groups: A list of parameter groups. Each group must set
            ``use_muon`` to ``True`` (Muon hyperparameters) or ``False``
            (AdamW hyperparameters).
    """

    def __init__(self, param_groups):
        defaults: dict = {}
        for group in param_groups:
            if "use_muon" not in group:
                raise ValueError(
                    "Each parameter group passed to MuonWithAuxAdam must set "
                    f"'use_muon'. Received group with keys: {sorted(group.keys())}."
                )

            if group["use_muon"]:
                group.setdefault("lr", 0.02)
                group.setdefault("momentum", 0.95)
                group.setdefault("weight_decay", 0.0)
                group.setdefault("nesterov", True)
                group.setdefault("ns_steps", 5)
            else:
                group.setdefault("lr", 3e-4)
                group.setdefault("betas", (0.9, 0.999))
                group.setdefault("eps", 1e-8)
                group.setdefault("weight_decay", 0.0)

        super().__init__(param_groups, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            if group["use_muon"]:
                for p in group["params"]:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    state = self.state[p]
                    if "momentum_buffer" not in state:
                        state["momentum_buffer"] = torch.zeros_like(p)

                    update = _muon_update(
                        p.grad,
                        state["momentum_buffer"],
                        beta=group["momentum"],
                        ns_steps=group["ns_steps"],
                        nesterov=group["nesterov"],
                    )
                    p.mul_(1.0 - group["lr"] * group["weight_decay"])
                    p.add_(update, alpha=-group["lr"])
            else:
                for p in group["params"]:
                    if p.grad is None:
                        p.grad = torch.zeros_like(p)
                    state = self.state[p]
                    if "step" not in state:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)

                    state["step"] += 1
                    beta1, beta2 = group["betas"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.lerp_(p.grad, 1.0 - beta1)
                    exp_avg_sq.lerp_(p.grad.square(), 1.0 - beta2)

                    bias_correction1 = 1.0 - beta1 ** state["step"]
                    bias_correction2 = 1.0 - beta2 ** state["step"]
                    denom = (exp_avg_sq / bias_correction2).sqrt().add_(group["eps"])
                    update = (exp_avg / bias_correction1) / denom

                    p.mul_(1.0 - group["lr"] * group["weight_decay"])
                    p.add_(update, alpha=-group["lr"])

        return loss


def build_muon_optimizer(
    parameters,
    lr: float,
    weight_decay: float,
    momentum: float = 0.95,
    nesterov: bool = True,
    ns_steps: int = 5,
    adamw_betas: tuple[float, float] = (0.9, 0.999),
    adamw_eps: float = 1e-8,
):
    """
    Build a ``MuonWithAuxAdam`` optimizer from an iterable of parameters.

    The parameters are split automatically: tensors with ``ndim >= 2`` use
    Muon, and all other tensors use AdamW.

    Args:
        parameters: Iterable of ``torch.nn.Parameter`` (e.g. ``model.parameters()``).
        lr: Learning rate applied to both Muon and AdamW parameter groups.
        weight_decay: Decoupled weight decay applied to both groups.
        momentum: Heavy-ball momentum coefficient for Muon (default 0.95).
        nesterov: Whether to use Nesterov look-ahead for Muon (default True).
        ns_steps: Number of Newton-Schulz iterations for Muon (default 5).
        adamw_betas: AdamW beta coefficients for the auxiliary group.
        adamw_eps: AdamW epsilon for the auxiliary group.

    Returns:
        An instance of ``MuonWithAuxAdam``.
    """
    muon_params = []
    adamw_params = []
    for p in parameters:
        if not p.requires_grad:
            continue
        if p.ndim >= 2:
            muon_params.append(p)
        else:
            adamw_params.append(p)

    groups = []
    if muon_params:
        groups.append(
            {
                "params": muon_params,
                "use_muon": True,
                "lr": lr,
                "momentum": momentum,
                "weight_decay": weight_decay,
                "nesterov": nesterov,
                "ns_steps": ns_steps,
            }
        )
    if adamw_params:
        groups.append(
            {
                "params": adamw_params,
                "use_muon": False,
                "lr": lr,
                "weight_decay": weight_decay,
                "betas": adamw_betas,
                "eps": adamw_eps,
            }
        )
    if not groups:
        raise ValueError(
            "build_muon_optimizer received no trainable parameters. "
            "Ensure the model has parameters with requires_grad=True."
        )
    return MuonWithAuxAdam(groups)
