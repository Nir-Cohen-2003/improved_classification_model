"""
Weight loading utilities for model checkpoints.
"""

from typing import Dict, Any
import torch
import torch.nn as nn
import numpy as np


def compute_class_weight_from_meta(meta: dict, false_negative_penalty: float = 1.0):
    """
    Compute class weights from metadata written by the datamodule (meta contains 'counts' or explicit fields).
    """
    if not meta:
        return torch.tensor([1.0, 1.0], dtype=torch.float32)

    counts = meta.get("counts", {})
    # counts keys might be strings; normalize to ints
    norm_counts = {}
    max_idx = -1
    total = meta.get("total", None)
    if isinstance(counts, dict) and counts:
        for k, v in counts.items():
            try:
                ik = int(k)
            except Exception:
                continue
            norm_counts[ik] = int(v)
            max_idx = max(max_idx, ik)
    # If meta provides num_classes or neg_count directly, use those
    if max_idx == -1:
        num_classes = meta.get("num_classes")
        if num_classes is None:
            # fallback: assume binary with last index = 1
            num_classes = 2
        max_idx = num_classes - 1

    num_classes = meta.get("num_classes", max_idx + 1)
    neg_idx = num_classes - 1

    # build count array
    count_arr = np.zeros(num_classes, dtype=np.float64)
    for idx, c in norm_counts.items():
        if 0 <= idx < num_classes:
            count_arr[idx] = c

    # if total not provided, sum counts
    if total is None:
        total = int(count_arr.sum())

    # safe defaults
    if total == 0:
        return torch.tensor([1.0] * max(2, num_classes), dtype=torch.float32)

    neg_count = meta.get("neg_count", None)
    if neg_count is None:
        neg_count = int(count_arr[neg_idx]) if 0 <= neg_idx < len(count_arr) else 0

    weights = np.ones(num_classes, dtype=np.float32)
    eps = 1e-6

    if neg_count <= 0:
        for c in range(num_classes - 1):
            weights[c] = float(10.0 * false_negative_penalty)
        weights[neg_idx] = 1.0
        return torch.tensor(weights, dtype=torch.float32)

    for c in range(num_classes - 1):
        if count_arr[c] <= 0:
            weights[c] = float(10.0 * false_negative_penalty)
        else:
            weights[c] = float(
                (neg_count / (count_arr[c] + eps)) * false_negative_penalty
            )

    weights[neg_idx] = 1.0
    return torch.tensor(weights, dtype=torch.float32)


def load_weights(model: nn.Module, checkpoint_path: str, mode: str):
    """
    Load weights into the model based on the mode.
    
    Args:
        model: The model to load weights into
        checkpoint_path: Path to the checkpoint file
        mode: Loading mode - "strict", "encoder_only", "finetuned_encoder", "finetuned_full"
    """
    print(f"[load_weights] Loading weights from {checkpoint_path} with mode='{mode}'")

    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict")
    if state_dict is None:
        raise ValueError(
            "Checkpoint does not contain 'state_dict'; cannot load weights. "
            f"checkpoint_path={checkpoint_path}, keys={list(checkpoint.keys())}"
        )

    # Adjust state_dict keys (remove 'model.' prefix if it exists, as we are loading into the model directly, not LitModule)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("model."):
            new_state_dict[k.replace("model.", "")] = v
        else:
            new_state_dict[k] = v

    if mode == "strict":
        model.load_state_dict(new_state_dict, strict=True)
        print("[load_weights] Strict load successful.")

    elif mode == "encoder_only":
        # Load only encoder weights from a pretraining checkpoint
        # Assumption: both source and target models have an 'encoder' attribute (SpectralEncoder)
        encoder_dict = {
            k: v for k, v in new_state_dict.items() if k.startswith("encoder.")
        }

        if not encoder_dict:
            raise ValueError(
                "No 'encoder.' keys found in checkpoint for encoder_only load; "
                f"checkpoint_path={checkpoint_path}"
            )

        missing, unexpected = model.load_state_dict(encoder_dict, strict=False)
        print(
            f"[load_weights] Encoder load complete (from pretrain). Missing keys: {len(missing)}, "
            f"Unexpected keys: {len(unexpected)}"
        )
        # We expect missing keys (heads)

    elif mode == "finetuned_encoder":
        # Load only encoder weights from a finetuned model (Stage 3 checkpoint)
        encoder_dict = {
            k: v for k, v in new_state_dict.items() if k.startswith("encoder.")
        }

        if not encoder_dict:
            raise ValueError(
                "No 'encoder.' keys found in finetuned checkpoint for finetuned_encoder load; "
                f"checkpoint_path={checkpoint_path}"
            )

        missing, unexpected = model.load_state_dict(encoder_dict, strict=False)
        print(
            f"[load_weights] Encoder load complete (from finetuned model). Missing keys: {len(missing)}, "
            f"Unexpected keys: {len(unexpected)}"
        )
        # We expect missing keys (the classifier head from the new model)

    elif mode == "finetuned_full":
        # Load full model (encoder + classifier) from a finetuned checkpoint
        # This loads everything and allows fine-tuning from a previous finetuned state
        missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
        print(
            f"[load_weights] Full model load complete (from finetuned model). Missing keys: {len(missing)}, "
            f"Unexpected keys: {len(unexpected)}"
        )

    else:
        # Resume handled by Trainer.fit(ckpt_path=...) usually, but if we want to load weights manually:
        model.load_state_dict(new_state_dict, strict=False)
        print("[load_weights] Loose load successful.")


def verify_compatibility(encoder_output_dim: int, head_input_dim: int):
    """
    Verify that loaded encoder and head are compatible.
    Raises ValueError if dimensions don't match.
    
    Args:
        encoder_output_dim: Output dimension of the encoder
        head_input_dim: Input dimension expected by the head
    """
    if encoder_output_dim != head_input_dim:
        raise ValueError(
            f"Dimension mismatch between encoder and head:\n"
            f"  Encoder output dimension: {encoder_output_dim}\n"
            f"  Head input dimension: {head_input_dim}\n"
            f"Cannot combine these models. Ensure Stage 1 and Stage 2 were "
            f"trained with compatible configurations (same encoder architecture)."
        )
    
    print(f"[verify_compatibility] ✓ Encoder output ({encoder_output_dim}) matches head input ({head_input_dim})")
