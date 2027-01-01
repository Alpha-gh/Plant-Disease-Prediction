"""Validation evaluation, error analysis, and test-set inference pipeline."""

from __future__ import annotations

import contextlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

from src.dataset import FlatImageDataset, get_transforms
from src.model import build_model
from src.utils import load_config


def _autocast_context(use_amp: bool) -> contextlib.AbstractContextManager[Any]:
    """Return CUDA AMP autocast context when enabled, or a no-op context."""
    if use_amp:
        return torch.amp.autocast("cuda")
    return contextlib.nullcontext()


def _format_label(class_name: str, multiline: bool = True) -> str:
    """Format PlantVillage-style class names cleanly for plots."""
    sep = "\n" if multiline else " - "
    return class_name.replace("___", sep).replace("_", " ")


def load_checkpoint_model(
    checkpoint_path: str | Path,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Restore a trained model and metadata from a checkpoint file."""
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


@torch.no_grad()
def evaluate_validation(
    model: torch.nn.Module,
    val_loader: DataLoader[Any],
    class_names: list[str],
    device: torch.device,
    use_amp: bool,
) -> tuple[list[int], list[int], list[float], list[dict[str, Any]]]:
    """Run validation inference and collect predictions and misclassifications."""
    val_dataset = val_loader.dataset
    assert isinstance(val_dataset, datasets.ImageFolder)

    all_targets: list[int] = []
    all_preds: list[int] = []
    all_confs: list[float] = []
    misclassified: list[dict[str, Any]] = []

    sample_offset = 0
    for images, labels in tqdm(val_loader, desc="Evaluating [Val]", leave=False):
        batch_size = labels.size(0)
        images = images.to(device, non_blocking=True)

        with _autocast_context(use_amp):
            logits = model(images)

        probs = logits.float().softmax(dim=1)
        confs, preds = probs.max(dim=1)

        targets_list = labels.tolist()
        preds_list = preds.cpu().tolist()
        confs_list = confs.cpu().tolist()

        all_targets.extend(targets_list)
        all_preds.extend(preds_list)
        all_confs.extend(confs_list)

        for i in range(batch_size):
            if preds_list[i] != targets_list[i]:
                image_path = val_dataset.samples[sample_offset + i][0]
                misclassified.append(
                    {
                        "image_path": str(image_path),
                        "true_label": class_names[targets_list[i]],
                        "predicted_label": class_names[preds_list[i]],
                        "confidence": round(confs_list[i], 6),
                    }
                )

        sample_offset += batch_size

    return all_targets, all_preds, all_confs, misclassified


def save_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
    output_path: Path,
) -> Path:
    """Plot and save a 38x38 confusion matrix heatmap."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import seaborn as sns

    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))
    short_labels = [_format_label(name, multiline=False) for name in class_names]

    fig, ax = plt.subplots(figsize=(20, 18))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=short_labels,
        yticklabels=short_labels,
        cbar=True,
        annot_kws={"size": 6},
        linewidths=0.25,
        linecolor="#e5e7eb",
        ax=ax,
    )
    ax.set_title("Validation Confusion Matrix (38 Classes)", fontsize=16, pad=16)
    ax.set_xlabel("Predicted Class", fontsize=12, labelpad=10)
    ax.set_ylabel("True Class", fontsize=12, labelpad=10)
    plt.xticks(rotation=90, fontsize=8)
    plt.yticks(rotation=0, fontsize=8)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def save_misclassified_grid(
    misclassified: list[dict[str, Any]],
    output_path: Path,
    max_images: int = 8,
) -> Path | None:
    """Save a grid of up to 8 misclassified validation images."""
    if not misclassified:
        return None

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ordered = sorted(misclassified, key=lambda r: r["confidence"], reverse=True)[:max_images]
    n = len(ordered)
    cols = min(4, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4.4 * cols, 4.9 * rows), squeeze=False)
    for i, ax in enumerate(axes.flat):
        if i < n:
            row = ordered[i]
            with Image.open(row["image_path"]) as img:
                ax.imshow(img.convert("RGB"))
            true_txt = _format_label(row["true_label"], multiline=False)
            pred_txt = _format_label(row["predicted_label"], multiline=False)
            conf_pct = row["confidence"] * 100.0
            ax.set_title(
                f"True: {true_txt}\nPred: {pred_txt}\nConf: {conf_pct:.2f}%",
                fontsize=7.8,
                color="#b91c1c",
                pad=8,
            )
        ax.axis("off")

    fig.suptitle(
        f"Misclassified Validation Samples ({len(misclassified)} total)",
        fontsize=13,
        y=0.98,
    )
    fig.subplots_adjust(top=0.88, hspace=0.42, wspace=0.18)
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


@torch.no_grad()
def predict_test_set(
    model: torch.nn.Module,
    test_dir: str | Path,
    image_size: int,
    class_names: list[str],
    device: torch.device,
    use_amp: bool,
    batch_size: int = 32,
    num_workers: int = 0,
) -> tuple[pd.DataFrame, FlatImageDataset]:
    """Run batch inference on the flat unlabeled test directory."""
    _, val_transform = get_transforms(image_size)
    test_dataset = FlatImageDataset(root_dir=test_dir, transform=val_transform)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device.type == "cuda"),
    )

    records: list[dict[str, Any]] = []
    for images, filenames in tqdm(test_loader, desc="Predicting [Test]", leave=False):
        images = images.to(device, non_blocking=True)
        with _autocast_context(use_amp):
            logits = model(images)

        probs = logits.float().softmax(dim=1)
        confs, preds = probs.max(dim=1)

        for fname, pred_idx, conf in zip(filenames, preds.cpu().tolist(), confs.cpu().tolist()):
            records.append(
                {
                    "filename": fname,
                    "predicted_class": class_names[pred_idx],
                    "predicted_idx": pred_idx,
                    "confidence": round(conf, 6),
                }
            )

    df = pd.DataFrame(records)
    return df, test_dataset


def _select_diverse_indices(filenames: list[str], count: int) -> list[int]:
    """Select indices spread across distinct filename prefixes (round-robin)."""
    import re

    groups: dict[str, list[int]] = {}
    for idx, name in enumerate(filenames):
        stem = Path(name).stem
        prefix = re.sub(r"\d+$", "", stem)
        groups.setdefault(prefix, []).append(idx)

    selected: list[int] = []
    round_idx = 0
    keys = sorted(groups.keys())
    while len(selected) < min(count, len(filenames)):
        added = False
        for key in keys:
            items = groups[key]
            if round_idx < len(items):
                selected.append(items[round_idx])
                added = True
                if len(selected) == min(count, len(filenames)):
                    break
        if not added:
            break
        round_idx += 1
    return selected


def save_test_predictions_grid(
    predictions_df: pd.DataFrame,
    test_dir: str | Path,
    output_path: Path,
    num_images: int = 12,
) -> Path:
    """Save a 3x4 grid of test images annotated with predicted class and confidence."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    test_root = Path(test_dir)
    selected_indices = _select_diverse_indices(predictions_df["filename"].tolist(), num_images)

    fig, axes = plt.subplots(3, 4, figsize=(15, 11))
    for i, ax in enumerate(axes.flat):
        if i < len(selected_indices):
            row = predictions_df.iloc[selected_indices[i]]
            img_path = test_root / row["filename"]
            with Image.open(img_path) as img:
                ax.imshow(img.convert("RGB"))
            pred_label = _format_label(str(row["predicted_class"]), multiline=True)
            conf_pct = float(row["confidence"]) * 100.0
            ax.set_title(
                f"{row['filename']}\n{pred_label} ({conf_pct:.1f}%)",
                fontsize=8.5,
            )
        ax.axis("off")

    fig.suptitle("Test Set Predictions (12 Diverse Samples)", fontsize=14, y=1.01)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    """Run full validation evaluation, error analysis, and test inference."""
    config = load_config("configs/config.yaml")
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_model.pth"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    model, checkpoint = load_checkpoint_model(checkpoint_path, device)
    model_name = str(checkpoint["model_name"])
    num_classes = int(checkpoint["num_classes"])
    class_names: list[str] = list(checkpoint["class_names"])
    image_size = int(checkpoint["image_size"])
    best_epoch = checkpoint.get("epoch", "?")

    print(
        f"Loaded checkpoint: {checkpoint_path} | model={model_name} | "
        f"classes={num_classes} | image_size={image_size} | best_epoch={best_epoch}"
    )
    print(f"Device: {device}" + (f" ({torch.cuda.get_device_name(0)}) | AMP: enabled" if use_amp else " | AMP: disabled"))

    # Validation DataLoader (using checkpoint image_size for consistency)
    _, val_transform = get_transforms(image_size)
    valid_dir = Path(config["data"]["valid_dir"])
    val_dataset = datasets.ImageFolder(root=valid_dir, transform=val_transform)
    assert val_dataset.classes == class_names, (
        "Validation classes do not match checkpoint class_names."
    )

    num_workers = int(config["num_workers"])
    val_loader = DataLoader(
        val_dataset,
        batch_size=int(config["batch_size"]),
        shuffle=False,
        num_workers=num_workers,
        pin_memory=use_amp,
        persistent_workers=(num_workers > 0),
    )

    y_true, y_pred, _, misclassified = evaluate_validation(
        model=model,
        val_loader=val_loader,
        class_names=class_names,
        device=device,
        use_amp=use_amp,
    )

    val_acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    print("\n=== Validation Metrics ===")
    print(f"Total validation samples: {len(y_true)}")
    print(f"Accuracy:                 {val_acc:.6f} ({val_acc * 100:.4f}%)")
    print(f"Macro-F1:                 {macro_f1:.6f}")
    print(f"Weighted-F1:              {weighted_f1:.6f}")
    print(f"Misclassified samples:    {len(misclassified)} / {len(y_true)}")

    # Save classification reports (TXT + JSON)
    report_txt = classification_report(
        y_true, y_pred, target_names=class_names, digits=4, zero_division=0
    )
    report_dict = classification_report(
        y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0
    )
    (output_dir / "classification_report.txt").write_text(report_txt, encoding="utf-8")
    (output_dir / "classification_report.json").write_text(
        json.dumps(report_dict, indent=2), encoding="utf-8"
    )

    # Save confusion matrix
    cm_path = save_confusion_matrix(
        y_true, y_pred, class_names, output_dir / "confusion_matrix.png"
    )

    # Save misclassified CSV & grid
    misc_csv_path = output_dir / "misclassified.csv"
    misc_df = pd.DataFrame(
        misclassified,
        columns=["image_path", "true_label", "predicted_label", "confidence"],
    )
    misc_df.to_csv(misc_csv_path, index=False)

    misc_grid_path = save_misclassified_grid(
        misclassified, output_dir / "misclassified_grid.png", max_images=8
    )

    # Test set inference
    test_dir = config["data"]["test_dir"]
    test_df, test_dataset = predict_test_set(
        model=model,
        test_dir=test_dir,
        image_size=image_size,
        class_names=class_names,
        device=device,
        use_amp=use_amp,
        batch_size=int(config["batch_size"]),
        num_workers=0,
    )
    test_csv_path = output_dir / "test_predictions.csv"
    test_df.to_csv(test_csv_path, index=False)
    test_grid_path = save_test_predictions_grid(
        test_df, test_dir, output_dir / "test_predictions_grid.png", num_images=12
    )

    print(f"\n=== Saved Evaluation Artifacts ===")
    print(f"- {output_dir / 'classification_report.txt'}")
    print(f"- {output_dir / 'classification_report.json'}")
    print(f"- {cm_path}")
    print(f"- {misc_csv_path}")
    if misc_grid_path is not None:
        print(f"- {misc_grid_path}")
    else:
        print("- misclassified_grid.png (skipped: 0 misclassifications)")
    print(f"- {test_csv_path} ({len(test_dataset)} images)")
    print(f"- {test_grid_path}")

    print("\n=== Sample Test Predictions (first 10) ===")
    print(test_df.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
