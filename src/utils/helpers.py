"""
Utility functions for distributed training, tensor operations, and model management.

Provides helpers for rank-aware printing, tensor padding/masking, dropout control,
and LoRA weight merging needed for saving FSDP-sharded PEFT models.
"""

import logging
import os
import re
from typing import Dict, Optional

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)


def rank0_print(*args, **kwargs) -> None:
    """Print only on rank 0 in distributed training."""
    if on_rank0():
        print(*args, **kwargs)


def on_rank0() -> bool:
    """Check if the current process is rank 0."""
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def pad_to_length(
    tensor: torch.Tensor,
    length: int,
    pad_value: int,
    dim: int = -1,
) -> torch.Tensor:
    """Pad a tensor along a dimension to a target length.

    Args:
        tensor: Input tensor.
        length: Target length.
        pad_value: Value to use for padding.
        dim: Dimension to pad along.

    Returns:
        Padded tensor.
    """
    if tensor.size(dim) >= length:
        return tensor

    pad_size = list(tensor.shape)
    pad_size[dim] = length - tensor.size(dim)
    padding = torch.full(pad_size, pad_value, dtype=tensor.dtype, device=tensor.device)
    return torch.cat([tensor, padding], dim=dim)


def clip_by_value(
    tensor: torch.Tensor,
    min_value: float,
    max_value: float,
) -> torch.Tensor:
    """Clip tensor values to a range.

    Args:
        tensor: Input tensor.
        min_value: Minimum allowed value.
        max_value: Maximum allowed value.

    Returns:
        Clipped tensor.
    """
    return torch.max(torch.min(tensor, torch.tensor(max_value)), torch.tensor(min_value))


def masked_mean(
    values: torch.Tensor,
    mask: torch.Tensor,
    dim: Optional[int] = None,
) -> torch.Tensor:
    """Compute mean of values where mask is True.

    Args:
        values: Input tensor.
        mask: Boolean or float mask tensor.
        dim: Dimension to reduce over.

    Returns:
        Masked mean.
    """
    if dim is not None:
        return (values * mask).sum(dim=dim) / mask.sum(dim=dim).clamp(min=1)
    return (values * mask).sum() / mask.sum().clamp(min=1)


def masked_var(
    values: torch.Tensor,
    mask: torch.Tensor,
    dim: Optional[int] = None,
    unbiased: bool = True,
) -> torch.Tensor:
    """Compute variance of values where mask is True.

    Args:
        values: Input tensor.
        mask: Boolean or float mask tensor.
        dim: Dimension to reduce over.
        unbiased: Whether to use Bessel's correction.

    Returns:
        Masked variance.
    """
    mean = masked_mean(values, mask, dim=dim)
    if dim is not None:
        mean = mean.unsqueeze(dim)
    centered = (values - mean) ** 2
    n = mask.sum(dim=dim).clamp(min=1)
    if unbiased:
        n = (n - 1).clamp(min=1)
    if dim is not None:
        return (centered * mask).sum(dim=dim) / n
    return (centered * mask).sum() / n


def entropy_from_logits(logits: torch.Tensor) -> torch.Tensor:
    """Compute average token-wise entropy from logits.

    Args:
        logits: Tensor of shape (batch, seq_len, vocab_size).

    Returns:
        Average entropy per sequence element.
    """
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)
    return -(probs * log_probs).sum(dim=-1).mean()


def formatted_dict(d: Dict, decimal: int = 4) -> Dict:
    """Format float values in a dictionary for display.

    Args:
        d: Dictionary with numeric values.
        decimal: Number of decimal places.

    Returns:
        Dictionary with formatted string values.
    """
    return {k: f"{v:.{decimal}f}" if isinstance(v, float) else v for k, v in d.items()}


def disable_dropout(model: torch.nn.Module) -> None:
    """Disable all dropout layers in a model.

    This is standard practice for preference optimization methods like DPO
    to reduce variance during training.

    Args:
        model: PyTorch model.
    """
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0


def get_base_model_state_dict_from_peft(
    peft_state_dict: Dict[str, torch.Tensor],
    lora_alpha: int,
    lora_r: int,
) -> Dict[str, torch.Tensor]:
    """Merge LoRA adapter weights into base model weights.

    Computes: base_weight += (lora_B @ lora_A) * (alpha / r)

    This manual merge is necessary when using FSDP, where the standard
    PEFT merge_and_unload() method may fail.

    Args:
        peft_state_dict: State dict containing both base and LoRA weights.
        lora_alpha: LoRA alpha scaling factor.
        lora_r: LoRA rank.

    Returns:
        State dict with LoRA weights merged into base weights.
    """
    base_state_dict = {}
    lora_a_keys = {}
    lora_b_keys = {}

    for key, value in peft_state_dict.items():
        if "lora_A" in key:
            # Extract the base parameter name
            base_key = re.sub(r"\.lora_A\.default", "", key)
            base_key = re.sub(r"base_model\.model\.", "", base_key)
            lora_a_keys[base_key] = value
        elif "lora_B" in key:
            base_key = re.sub(r"\.lora_B\.default", "", key)
            base_key = re.sub(r"base_model\.model\.", "", base_key)
            lora_b_keys[base_key] = value
        elif "lora_" not in key and "modules_to_save" not in key:
            clean_key = re.sub(r"base_model\.model\.", "", key)
            base_state_dict[clean_key] = value

    # Merge LoRA weights
    scaling = lora_alpha / lora_r
    for key in lora_a_keys:
        if key in base_state_dict and key in lora_b_keys:
            lora_a = lora_a_keys[key]
            lora_b = lora_b_keys[key]
            base_state_dict[key] = base_state_dict[key] + (lora_b @ lora_a) * scaling
            logger.debug(f"Merged LoRA weights for {key}")

    return base_state_dict


def print_gpu_memory(prefix: str = "") -> None:
    """Print GPU memory usage for all visible devices.

    Args:
        prefix: Optional prefix string for the log message.
    """
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(i) / 1e9
        logger.info(f"{prefix}GPU {i}: {allocated:.2f} GB allocated")
