"""Dataset loading, preprocessing, augmentation pipeline, and sanity check."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms

from src.utils import load_config, set_seed

IMAGENET_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
IMAGE_EXTENSIONS: frozenset[str] = frozenset(
    {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
)


def get_transforms(
    image_size: int,
) -> tuple[transforms.Compose, transforms.Compose]:
    """Build training and validation/test image transform pipelines.

    Args:
        image_size: Target height and width in pixels.

    Returns:
        Tuple of ``(train_transform, val_transform)``.
    """
    normalize = transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)

    train_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            normalize,
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            normalize,
        ]
    )

    return train_transform, val_transform


class FlatImageDataset(Dataset[tuple[Any, str]]):
    """Dataset for unlabeled images stored directly inside a single folder.

    Returns ``(image_tensor, filename)`` pairs suitable for test inference.
    """

    def __init__(
        self,
        root_dir: str | Path,
        transform: Callable[[Image.Image], Any] | None = None,
    ) -> None:
        self.root_dir = Path(root_dir)
        if not self.root_dir.is_dir():
            raise FileNotFoundError(f"Test image directory not found: {self.root_dir}")

        self.transform = transform
        self.image_paths: list[Path] = sorted(
            (
                path
                for path in self.root_dir.iterdir()
                if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=lambda p: p.name.lower(),
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> tuple[Any, str]:
        image_path = self.image_paths[idx]
        with Image.open(image_path) as img:
            image = img.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, image_path.name


def get_dataloaders(
    config: dict[str, Any],
) -> tuple[DataLoader[Any], DataLoader[Any], list[str]]:
    """Create training and validation DataLoaders from configuration.

    Args:
        config: Loaded YAML configuration dictionary.

    Returns:
        Tuple of ``(train_loader, val_loader, class_names)``.

    Raises:
        FileNotFoundError: If ``train_dir`` or ``valid_dir`` does not exist.
        AssertionError: If train and validation class lists do not match.
    """
    data_cfg = config["data"]
    train_dir = Path(data_cfg["train_dir"])
    valid_dir = Path(data_cfg["valid_dir"])

    if not train_dir.is_dir():
        raise FileNotFoundError(f"Training directory not found: {train_dir}")
    if not valid_dir.is_dir():
        raise FileNotFoundError(f"Validation directory not found: {valid_dir}")

    image_size = int(config["image_size"])
    batch_size = int(config["batch_size"])
    num_workers = int(config["num_workers"])

    train_transform, val_transform = get_transforms(image_size)

    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=valid_dir, transform=val_transform)

    assert train_dataset.classes == val_dataset.classes, (
        "Class mismatch between train and validation datasets: "
        f"train has {len(train_dataset.classes)} classes, "
        f"valid has {len(val_dataset.classes)} classes."
    )

    persistent_workers = num_workers > 0

    train_loader: DataLoader[Any] = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
    )

    val_loader: DataLoader[Any] = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=persistent_workers,
    )

    return train_loader, val_loader, list(train_dataset.classes)


def save_class_mapping(
    class_to_idx: dict[str, int],
    output_dir: str | Path,
) -> Path:
    """Save ``class_to_idx`` and ``idx_to_class`` mappings to JSON.

    Args:
        class_to_idx: Mapping from class name to integer label index.
        output_dir: Directory where ``class_to_idx.json`` will be written.

    Returns:
        Path to the saved JSON file.
    """
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    sorted_items = sorted(class_to_idx.items(), key=lambda item: item[1])
    ordered_class_to_idx = dict(sorted_items)
    idx_to_class = {str(idx): cls_name for cls_name, idx in sorted_items}

    mapping_file = out_path / "class_to_idx.json"
    with mapping_file.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "class_to_idx": ordered_class_to_idx,
                "idx_to_class": idx_to_class,
            },
            file,
            indent=2,
        )

    return mapping_file


def _summarize_split(dataset: datasets.ImageFolder) -> dict[str, float | int]:
    """Compute total and per-class min/max/mean counts for an ImageFolder split."""
    counts = Counter(dataset.targets)
    per_class = [counts.get(idx, 0) for idx in range(len(dataset.classes))]
    return {
        "total": len(dataset),
        "min": min(per_class),
        "max": max(per_class),
        "mean": sum(per_class) / len(per_class),
    }


def _unnormalize(image_tensor: torch.Tensor) -> np.ndarray:
    """Convert a normalized CHW tensor back to an RGB HWC array in ``[0, 1]``."""
    mean = torch.tensor(IMAGENET_MEAN, dtype=image_tensor.dtype).view(3, 1, 1)
    std = torch.tensor(IMAGENET_STD, dtype=image_tensor.dtype).view(3, 1, 1)
    img = image_tensor.detach().cpu() * std + mean
    img = img.clamp(0.0, 1.0)
    return img.permute(1, 2, 0).numpy()


def _format_label(class_name: str) -> str:
    """Format PlantVillage-style class labels cleanly across two lines."""
    return class_name.replace("___", "\n").replace("_", " ")


def _save_sample_grid(
    images: torch.Tensor,
    labels: torch.Tensor,
    class_names: list[str],
    output_path: Path,
    num_images: int = 8,
) -> Path:
    """Save a 2x4 grid of un-normalized training images with class labels."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(num_images, int(images.size(0)))
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for i, ax in enumerate(axes.flat):
        if i < n:
            ax.imshow(_unnormalize(images[i]))
            label_idx = int(labels[i].item())
            ax.set_title(_format_label(class_names[label_idx]), fontsize=9)
        ax.axis("off")

    fig.suptitle("Sample Training Batch (Un-normalized)", fontsize=13, y=1.02)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    """Run Phase 2 data pipeline sanity checks and save visual artifacts."""
    config = load_config("configs/config.yaml")
    set_seed(int(config["seed"]))

    output_dir = Path(config["output_dir"])
    train_loader, val_loader, class_names = get_dataloaders(config)
    train_dataset = train_loader.dataset
    val_dataset = val_loader.dataset

    assert isinstance(train_dataset, datasets.ImageFolder)
    assert isinstance(val_dataset, datasets.ImageFolder)

    mapping_path = save_class_mapping(train_dataset.class_to_idx, output_dir)

    _, val_transform = get_transforms(int(config["image_size"]))
    test_dataset = FlatImageDataset(
        root_dir=config["data"]["test_dir"],
        transform=val_transform,
    )

    train_stats = _summarize_split(train_dataset)
    val_stats = _summarize_split(val_dataset)

    print("=== Dataset Sanity Check ===")
    print(f"Classes: {len(class_names)} (expected: {config['data'].get('num_classes', 38)})")
    print(f"Train images: {train_stats['total']}")
    print(f"Valid images: {val_stats['total']}")
    print(f"Test images:  {len(test_dataset)}")
    print(
        f"Train per-class count -> min: {train_stats['min']}, "
        f"max: {train_stats['max']}, mean: {train_stats['mean']:.1f}"
    )
    print(
        f"Valid per-class count -> min: {val_stats['min']}, "
        f"max: {val_stats['max']}, mean: {val_stats['mean']:.1f}"
    )
    print(f"Saved class mapping: {mapping_path}")

    images, labels = next(iter(train_loader))
    print("\n=== Sample Training Batch ===")
    print(f"Images shape: {tuple(images.shape)}")
    print(f"Images dtype: {images.dtype}")
    print(f"Pixel range:  min={images.min().item():.4f}, max={images.max().item():.4f}")
    print(f"Labels shape: {tuple(labels.shape)}")

    grid_path = _save_sample_grid(
        images=images,
        labels=labels,
        class_names=class_names,
        output_path=output_dir / "sample_batch.png",
        num_images=8,
    )
    print(f"Saved sample batch grid: {grid_path}")


if __name__ == "__main__":
    main()
