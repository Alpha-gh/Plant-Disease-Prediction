"""Model architecture factory and parameter inspection utilities."""

from __future__ import annotations

import timm
import torch.nn as nn


def build_model(
    model_name: str,
    num_classes: int,
    pretrained: bool = True,
    drop_rate: float = 0.2,
) -> nn.Module:
    """Instantiate a classification model via ``timm``.

    Args:
        model_name: Backbone identifier supported by ``timm`` (e.g., ``efficientnet_b0``).
        num_classes: Number of target output classes.
        pretrained: Whether to load ImageNet-pretrained weights.
        drop_rate: Dropout probability applied before the classifier head.

    Returns:
        Configured PyTorch ``nn.Module``.
    """
    model: nn.Module = timm.create_model(
        model_name,
        pretrained=pretrained,
        num_classes=num_classes,
        drop_rate=drop_rate,
    )
    return model


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Count total and trainable parameters in a PyTorch module.

    Args:
        model: Model instance to inspect.

    Returns:
        Tuple of ``(total_params, trainable_params)``.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params
