"""Training and validation pipeline with AMP, early stopping, and logging."""

from __future__ import annotations

import argparse
import contextlib
import time
from pathlib import Path
from typing import Any

import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torch.utils.data import DataLoader
from torchvision import datasets
from tqdm import tqdm

from src.dataset import get_dataloaders, save_class_mapping
from src.model import build_model, count_parameters
from src.utils import load_config, set_seed


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the training script."""
    parser = argparse.ArgumentParser(
        description="Train a plant disease classification model with PyTorch."
    )
    parser.add_argument(
        "--config",
        type=str,
        default="configs/config.yaml",
        help="Path to the YAML configuration file.",
    )
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Run 1 epoch with at most 5 train batches and 2 val batches.",
    )
    return parser.parse_args()


def _autocast_context(use_amp: bool) -> contextlib.AbstractContextManager[Any]:
    """Return CUDA AMP autocast context when enabled, or a no-op context."""
    if use_amp:
        return torch.amp.autocast("cuda")
    return contextlib.nullcontext()


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    total_epochs: int,
    max_batches: int | None = None,
) -> tuple[float, float]:
    """Run one training epoch and return ``(loss, accuracy)``."""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    progress = tqdm(
        loader,
        total=min(len(loader), max_batches) if max_batches is not None else len(loader),
        desc=f"Epoch {epoch}/{total_epochs} [Train]",
        leave=False,
    )

    for step, (images, labels) in enumerate(progress):
        if max_batches is not None and step >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with _autocast_context(use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            optimizer.step()

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

        progress.set_postfix(
            loss=f"{running_loss / total:.4f}",
            acc=f"{correct / total:.4f}",
        )

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    return epoch_loss, epoch_acc


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: DataLoader[Any],
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
    epoch: int,
    total_epochs: int,
    max_batches: int | None = None,
) -> tuple[float, float, float]:
    """Run one validation epoch and return ``(loss, accuracy, macro_f1)``."""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    all_targets: list[int] = []
    all_preds: list[int] = []

    progress = tqdm(
        loader,
        total=min(len(loader), max_batches) if max_batches is not None else len(loader),
        desc=f"Epoch {epoch}/{total_epochs} [Val]  ",
        leave=False,
    )

    for step, (images, labels) in enumerate(progress):
        if max_batches is not None and step >= max_batches:
            break

        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        with _autocast_context(use_amp):
            logits = model(images)
            loss = criterion(logits, labels)

        batch_size = labels.size(0)
        running_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += batch_size

        all_targets.extend(labels.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())

        progress.set_postfix(
            loss=f"{running_loss / total:.4f}",
            acc=f"{correct / total:.4f}",
        )

    epoch_loss = running_loss / max(total, 1)
    epoch_acc = correct / max(total, 1)
    macro_f1 = float(f1_score(all_targets, all_preds, average="macro", zero_division=0))
    return epoch_loss, epoch_acc, macro_f1


def save_training_curves(history: list[dict[str, Any]], output_path: Path) -> Path:
    """Plot side-by-side loss and accuracy/macro-F1 curves from training history."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = pd.DataFrame(history)
    epochs = df["epoch"]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Left subplot: Loss
    axes[0].plot(epochs, df["train_loss"], marker="o", label="Train Loss")
    axes[0].plot(epochs, df["val_loss"], marker="s", label="Val Loss")
    axes[0].set_title("Training vs. Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend()

    # Right subplot: Accuracy & Macro F1
    axes[1].plot(epochs, df["train_acc"], marker="o", label="Train Acc")
    axes[1].plot(epochs, df["val_acc"], marker="s", label="Val Acc")
    axes[1].plot(epochs, df["val_macro_f1"], marker="^", label="Val Macro F1")
    axes[1].set_title("Training vs. Validation Accuracy / Macro F1")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Score")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend()

    fig.suptitle("Training Curves", fontsize=13)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return output_path


def main() -> None:
    """Execute training, checkpointing, early stopping, and metric logging."""
    args = parse_args()
    config = load_config(args.config)
    set_seed(int(config["seed"]))

    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"

    print(f"Using device: {device}", end="")
    if use_amp:
        print(f" ({torch.cuda.get_device_name(0)}) | AMP: enabled")
    else:
        print(" | AMP: disabled")

    train_loader, val_loader, class_names = get_dataloaders(config)
    if isinstance(train_loader.dataset, datasets.ImageFolder):
        save_class_mapping(train_loader.dataset.class_to_idx, output_dir)

    num_classes = len(class_names)
    model_name = str(config["model_name"])
    image_size = int(config["image_size"])
    lr = float(config["lr"])

    model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=True,
        drop_rate=0.2,
    ).to(device)

    total_params, trainable_params = count_parameters(model)
    print(
        f"Model: {model_name} | classes={num_classes} | "
        f"params={total_params:,} (trainable={trainable_params:,})"
    )

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=int(config["epochs"]),
        eta_min=1e-6,
    )
    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    total_epochs = 1 if args.smoke_test else int(config["epochs"])
    max_train_batches = 5 if args.smoke_test else None
    max_val_batches = 2 if args.smoke_test else None
    patience = 4

    if args.smoke_test:
        print(
            "Mode: SMOKE TEST (1 epoch, max 5 train batches, max 2 val batches)"
        )
    else:
        print(f"Mode: FULL TRAINING ({total_epochs} epochs, early stopping patience={patience})")

    best_val_f1 = -1.0
    epochs_without_improvement = 0
    history: list[dict[str, Any]] = []
    best_model_path = output_dir / "best_model.pth"
    history_path = output_dir / "history.csv"
    curves_path = output_dir / "training_curves.png"

    for epoch in range(1, total_epochs + 1):
        start_time = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            epoch=epoch,
            total_epochs=total_epochs,
            max_batches=max_train_batches,
        )

        val_loss, val_acc, val_macro_f1 = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            device=device,
            use_amp=use_amp,
            epoch=epoch,
            total_epochs=total_epochs,
            max_batches=max_val_batches,
        )

        scheduler.step()
        duration = time.perf_counter() - start_time

        record: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "val_macro_f1": val_macro_f1,
            "lr": current_lr,
            "duration_sec": duration,
        }
        history.append(record)
        pd.DataFrame(history).to_csv(history_path, index=False)

        saved_marker = ""
        if val_macro_f1 > best_val_f1:
            best_val_f1 = val_macro_f1
            epochs_without_improvement = 0
            checkpoint = {
                "model_state_dict": model.state_dict(),
                "model_name": model_name,
                "num_classes": num_classes,
                "class_names": class_names,
                "image_size": image_size,
                "epoch": epoch,
                "val_acc": val_acc,
                "val_macro_f1": val_macro_f1,
            }
            torch.save(checkpoint, best_model_path)
            saved_marker = " *saved*"
        else:
            epochs_without_improvement += 1

        print(
            f"Epoch {epoch:02d}/{total_epochs:02d} | "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_macro_f1:.4f} | "
            f"lr={current_lr:.2e} | time={duration:.1f}s{saved_marker}"
        )

        if not args.smoke_test and epochs_without_improvement >= patience:
            print(
                f"Early stopping triggered at epoch {epoch} "
                f"(no val_macro_f1 improvement for {patience} epochs)."
            )
            break

    save_training_curves(history, curves_path)
    print(f"\nTraining complete. Best val_macro_f1={best_val_f1:.4f}")
    print(f"Checkpoint: {best_model_path}")
    print(f"History:    {history_path}")
    print(f"Curves:     {curves_path}")


if __name__ == "__main__":
    main()
