"""Shared utilities for configuration, reproducibility, labels, and checkpointing."""

from __future__ import annotations

import contextlib
import os
import random
import re
from pathlib import Path
from typing import Any

import yaml


def set_seed(seed: int) -> None:
    """Set random seeds across Python, NumPy, and PyTorch for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def load_config(path: str | Path) -> dict[str, Any]:
    """Load and validate a YAML configuration file."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if not isinstance(config, dict):
        raise ValueError(
            f"Expected YAML config at {config_path} to be a mapping, "
            f"got {type(config).__name__}."
        )

    return config


def autocast_context(use_amp: bool) -> contextlib.AbstractContextManager[Any]:
    """Return a CUDA AMP autocast context when enabled, or a no-op context."""
    if use_amp:
        import torch

        return torch.amp.autocast("cuda")
    return contextlib.nullcontext()


def parse_class_label(raw_name: str) -> tuple[str, str, bool]:
    """Parse ``Species___Condition`` into ``(species, condition, is_healthy)``."""
    if "___" in raw_name:
        species_raw, condition_raw = raw_name.split("___", 1)
    else:
        species_raw, condition_raw = raw_name, "Unknown"

    species = " ".join(species_raw.replace("_", " ").split())
    condition = " ".join(condition_raw.replace("_", " ").split())
    is_healthy = condition.lower() == "healthy"
    return species, ("Healthy" if is_healthy else condition.title()), is_healthy


def format_class_label(raw_name: str, multiline: bool = False) -> str:
    """Format PlantVillage-style class names cleanly for plots and UI."""
    sep = "\n" if multiline else " - "
    return raw_name.replace("___", sep).replace("_", " ").strip()


def format_model_name(raw_name: str) -> str:
    """Convert timm backbone IDs like ``efficientnet_b0`` into display names."""
    return "-".join(
        "EfficientNet" if p.lower() == "efficientnet" else (p.upper() if len(p) <= 2 else p.capitalize())
        for p in raw_name.split("_")
    )


def select_diverse_paths(
    paths: list[Path],
    limit: int,
    exclude_healthy: bool = False,
) -> list[Path]:
    """Select up to ``limit`` paths spread round-robin across filename prefixes."""
    groups: dict[str, list[Path]] = {}
    for path in sorted(paths, key=lambda p: p.name.lower()):
        prefix = re.sub(r"\d+$", "", path.stem)
        if exclude_healthy and "healthy" in prefix.lower():
            continue
        groups.setdefault(prefix, []).append(path)

    selected: list[Path] = []
    keys = sorted(groups.keys())
    round_idx = 0
    target_count = min(limit, sum(len(v) for v in groups.values()))
    while len(selected) < target_count:
        for key in keys:
            items = groups[key]
            if round_idx < len(items):
                selected.append(items[round_idx])
                if len(selected) >= target_count:
                    return selected
        round_idx += 1
    return selected


def load_checkpoint_model(
    checkpoint_path: str | Path,
    device: Any,
) -> tuple[Any, dict[str, Any]]:
    """Restore a trained model (eval mode) and metadata dict from a checkpoint."""
    import torch

    from src.model import build_model

    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(
        model_name=str(checkpoint["model_name"]),
        num_classes=int(checkpoint["num_classes"]),
        pretrained=False,
        drop_rate=0.0,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint
