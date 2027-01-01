"""Dependency-free PyTorch Grad-CAM explainability module."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from src.dataset import IMAGE_EXTENSIONS, get_transforms
from src.evaluate import load_checkpoint_model
from src.utils import load_config


class GradCAM:
    """Compute class-discriminative Grad-CAM heatmaps via forward/backward hooks."""

    def __init__(self, model: nn.Module, target_layer: nn.Module) -> None:
        self.model = model
        self.target_layer = target_layer
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None
        self._handles: list[Any] = [
            target_layer.register_forward_hook(self._save_activations),
            target_layer.register_full_backward_hook(self._save_gradients),
        ]

    def _save_activations(
        self,
        module: nn.Module,
        inputs: tuple[torch.Tensor, ...],
        output: torch.Tensor,
    ) -> None:
        self.activations = output.detach()

    def _save_gradients(
        self,
        module: nn.Module,
        grad_input: tuple[torch.Tensor | None, ...],
        grad_output: tuple[torch.Tensor | None, ...],
    ) -> None:
        if grad_output[0] is not None:
            self.gradients = grad_output[0].detach()

    def remove_hooks(self) -> None:
        """Detach registered forward and backward hooks from the target layer."""
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> "GradCAM":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.remove_hooks()

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_class: int | None = None,
    ) -> tuple[np.ndarray, int, float]:
        """Generate a normalized 2D Grad-CAM heatmap in ``[0, 1]``.

        Args:
            input_tensor: Batch of shape ``(1, C, H, W)`` on the model's device.
            target_class: Optional target class index; defaults to argmax prediction.

        Returns:
            Tuple of ``(heatmap_2d, predicted_class_idx, confidence)``.
        """
        if input_tensor.ndim != 4 or input_tensor.size(0) != 1:
            raise ValueError(
                f"Expected input_tensor of shape (1, C, H, W), got {tuple(input_tensor.shape)}"
            )

        self.model.eval()
        self.model.zero_grad(set_to_none=True)
        self.activations = None
        self.gradients = None

        with torch.enable_grad():
            logits = self.model(input_tensor)
            probs = logits.detach().float().softmax(dim=1)
            class_idx = (
                int(logits.argmax(dim=1).item())
                if target_class is None
                else int(target_class)
            )
            confidence = float(probs[0, class_idx].item())
            score = logits[0, class_idx]
            score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        # Global average pool gradients across spatial dimensions (H, W)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(
            cam,
            size=input_tensor.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        cam_np = cam[0, 0].cpu().numpy().astype(np.float32)

        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        cam_norm = (cam_np - cam_min) / (cam_max - cam_min + 1e-8)
        return cam_norm, class_idx, confidence


def generate_gradcam_overlay(
    model: nn.Module,
    image_tensor: torch.Tensor,
    original_pil_image: Image.Image,
    target_class: int | None = None,
    target_layer: nn.Module | None = None,
    alpha: float = 0.45,
) -> tuple[int, float, np.ndarray]:
    """Generate a Grad-CAM RGB overlay without requiring OpenCV.

    Args:
        model: Trained PyTorch classification model (e.g., EfficientNet-B0).
        image_tensor: Preprocessed tensor of shape ``(C, H, W)`` or ``(1, C, H, W)``.
        original_pil_image: Original PIL image onto which the heatmap is blended.
        target_class: Optional class index to explain; defaults to top prediction.
        target_layer: Target feature layer. Defaults to ``model.bn2`` (the post-BN,
            post-SiLU output of EfficientNet-B0's final ``conv_head`` block fed into
            global average pooling) when present, falling back to ``model.conv_head``.
        alpha: Blend weight for the heatmap overlay in ``[0, 1]``.

    Returns:
        Tuple of ``(predicted_class_idx, confidence, overlay_rgb_uint8)``.
    """
    if target_layer is None:
        if hasattr(model, "bn2"):
            target_layer = getattr(model, "bn2")
        elif hasattr(model, "conv_head"):
            target_layer = getattr(model, "conv_head")
        else:
            raise AttributeError(
                "Model has neither `bn2` nor `conv_head`; please pass `target_layer` explicitly."
            )

    device = next(model.parameters()).device
    if image_tensor.ndim == 3:
        image_tensor = image_tensor.unsqueeze(0)
    input_tensor = image_tensor.to(device)

    with GradCAM(model, target_layer) as cam_extractor:
        cam_norm, class_idx, confidence = cam_extractor.generate(
            input_tensor=input_tensor,
            target_class=target_class,
        )

    orig_rgb_pil = original_pil_image.convert("RGB")
    orig_w, orig_h = orig_rgb_pil.size
    orig_rgb = np.asarray(orig_rgb_pil, dtype=np.float32) / 255.0

    # Resize heatmap to match original PIL image dimensions using bilinear resampling
    cam_resized = np.asarray(
        Image.fromarray((cam_norm * 255.0).astype(np.uint8)).resize(
            (orig_w, orig_h), resample=Image.BILINEAR
        ),
        dtype=np.float32,
    ) / 255.0

    jet_cmap = matplotlib.colormaps["jet"]
    heatmap_rgb = jet_cmap(cam_resized)[..., :3].astype(np.float32)

    blended = np.clip((1.0 - alpha) * orig_rgb + alpha * heatmap_rgb, 0.0, 1.0)
    overlay_rgb = (blended * 255.0).astype(np.uint8)
    return class_idx, confidence, overlay_rgb


def _pick_diverse_diseased_images(
    test_dir: Path,
    valid_dir: Path,
    count: int = 6,
) -> list[Path]:
    """Select diverse diseased leaf images, preferring the test directory."""
    candidates: list[Path] = []
    if test_dir.is_dir():
        test_files = sorted(
            (
                p
                for p in test_dir.iterdir()
                if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            ),
            key=lambda p: p.name.lower(),
        )
        seen_prefixes: set[str] = set()
        for path in test_files:
            prefix = re.sub(r"\d+$", "", path.stem)
            if "healthy" in prefix.lower():
                continue
            if prefix not in seen_prefixes:
                seen_prefixes.add(prefix)
                candidates.append(path)
                if len(candidates) >= count:
                    return candidates

    # Fallback: supplement from diverse diseased classes in valid/
    if len(candidates) < count and valid_dir.is_dir():
        diseased_dirs = sorted(
            d for d in valid_dir.iterdir() if d.is_dir() and "healthy" not in d.name.lower()
        )
        step = max(1, len(diseased_dirs) // max(1, count - len(candidates)))
        for d in diseased_dirs[::step]:
            imgs = sorted(
                p for p in d.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
            )
            if imgs:
                candidates.append(imgs[0])
                if len(candidates) >= count:
                    break

    return candidates[:count]


def _format_label(class_name: str) -> str:
    """Format PlantVillage-style class names cleanly across two lines."""
    return class_name.replace("___", "\n").replace("_", " ")


def main() -> None:
    """Generate a 3x2 paired Original vs. Grad-CAM showcase grid."""
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config = load_config("configs/config.yaml")
    output_dir = Path(config["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_model.pth"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint = load_checkpoint_model(checkpoint_path, device)
    class_names: list[str] = list(checkpoint["class_names"])
    image_size = int(checkpoint["image_size"])
    _, val_transform = get_transforms(image_size)

    image_paths = _pick_diverse_diseased_images(
        test_dir=Path(config["data"]["test_dir"]),
        valid_dir=Path(config["data"]["valid_dir"]),
        count=6,
    )

    if not image_paths:
        raise FileNotFoundError("No diseased leaf images found in test/ or valid/.")

    print(f"Generating Grad-CAM overlays for {len(image_paths)} images on {device}...")

    # 3 rows x 4 columns = 6 paired (Original | Grad-CAM Overlay) panels
    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for i, img_path in enumerate(image_paths):
        row = i // 2
        col = (i % 2) * 2
        ax_orig = axes[row, col]
        ax_cam = axes[row, col + 1]

        with Image.open(img_path) as img:
            pil_img = img.convert("RGB")

        image_tensor = val_transform(pil_img)
        pred_idx, confidence, overlay_rgb = generate_gradcam_overlay(
            model=model,
            image_tensor=image_tensor,
            original_pil_image=pil_img,
        )
        pred_name = class_names[pred_idx]
        conf_pct = confidence * 100.0

        ax_orig.imshow(pil_img)
        ax_orig.set_title(f"Original: {img_path.name}", fontsize=9)
        ax_orig.axis("off")

        ax_cam.imshow(overlay_rgb)
        ax_cam.set_title(
            f"Grad-CAM: {_format_label(pred_name)}\nConf: {conf_pct:.2f}%",
            fontsize=8.5,
        )
        ax_cam.axis("off")

        print(f"  [{i + 1}/{len(image_paths)}] {img_path.name} -> {pred_name} ({conf_pct:.2f}%)")

    fig.suptitle(
        "Grad-CAM Explainability Showcase (Original vs. Attribution Overlay)",
        fontsize=14,
        y=1.01,
    )
    plt.tight_layout()
    out_path = output_dir / "gradcam_grid.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved Grad-CAM grid: {out_path}")


if __name__ == "__main__":
    main()
