"""FastAPI backend serving the Plant Disease Classifier & Grad-CAM workbench."""

from __future__ import annotations

import base64
import io
import re
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator

import torch
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError

from src.dataset import IMAGE_EXTENSIONS, get_transforms
from src.gradcam import generate_gradcam_overlay
from src.model import build_model
from src.utils import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"
CHECKPOINT_PATH = REPO_ROOT / "outputs" / "best_model.pth"

_ALLOWED_UPLOAD_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class ModelState:
    """Thread-safe container holding the loaded PyTorch model and metadata."""

    def __init__(self) -> None:
        self.model: torch.nn.Module | None = None
        self.device: torch.device = torch.device("cpu")
        self.device_label: str = "CPU"
        self.model_name: str = "efficientnet_b0"
        self.display_model_name: str = "EfficientNet-B0"
        self.num_classes: int = 38
        self.class_names: list[str] = []
        self.image_size: int = 224
        self.val_acc: float | None = None
        self.val_macro_f1: float | None = None
        self.best_epoch: int | None = None
        self.val_transform: Any = None
        self.test_dir: Path | None = None
        self.lock = threading.Lock()


state = ModelState()


def _format_model_name(raw_name: str) -> str:
    """Convert timm model identifiers like ``efficientnet_b0`` into display names."""
    parts = raw_name.split("_")
    formatted = []
    for p in parts:
        if p.lower() == "efficientnet":
            formatted.append("EfficientNet")
        else:
            formatted.append(p.upper() if len(p) <= 2 else p.capitalize())
    return "-".join(formatted)


def _parse_class_label(raw_name: str) -> tuple[str, str, bool]:
    """Parse ``Species___Condition`` into ``(species, condition, is_healthy)``."""
    if "___" in raw_name:
        species_raw, condition_raw = raw_name.split("___", 1)
    else:
        species_raw, condition_raw = raw_name, "Unknown"

    species = " ".join(species_raw.replace("_", " ").split())
    condition = " ".join(condition_raw.replace("_", " ").split())
    is_healthy = condition.lower() == "healthy"
    condition_display = "Healthy" if is_healthy else condition.title()
    return species, condition_display, is_healthy


def _pil_to_b64_png(image: Image.Image) -> str:
    """Encode a PIL Image as a raw base64 PNG string."""
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _load_resources() -> None:
    """Load YAML config, dataset paths, and trained model checkpoint once."""
    if CONFIG_PATH.is_file():
        config = load_config(CONFIG_PATH)
        test_dir_raw = config.get("data", {}).get("test_dir")
        if test_dir_raw:
            candidate = (REPO_ROOT / test_dir_raw).resolve()
            if candidate.is_dir():
                state.test_dir = candidate

    if not CHECKPOINT_PATH.is_file():
        print(
            f"[WARN] Checkpoint not found at {CHECKPOINT_PATH}. "
            "Run `python -m src.train` before calling /api/predict."
        )
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)

    model_name = str(checkpoint["model_name"])
    num_classes = int(checkpoint["num_classes"])
    image_size = int(checkpoint["image_size"])
    class_names = list(checkpoint["class_names"])

    model = build_model(
        model_name=model_name,
        num_classes=num_classes,
        pretrained=False,
        drop_rate=0.0,
    ).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    _, val_transform = get_transforms(image_size)

    state.model = model
    state.device = device
    state.device_label = (
        f"CUDA · {torch.cuda.get_device_name(0)}" if device.type == "cuda" else "CPU"
    )
    state.model_name = model_name
    state.display_model_name = _format_model_name(model_name)
    state.num_classes = num_classes
    state.class_names = class_names
    state.image_size = image_size
    state.val_acc = (
        float(checkpoint["val_acc"]) if checkpoint.get("val_acc") is not None else None
    )
    state.val_macro_f1 = (
        float(checkpoint["val_macro_f1"])
        if checkpoint.get("val_macro_f1") is not None
        else None
    )
    state.best_epoch = (
        int(checkpoint["epoch"]) if checkpoint.get("epoch") is not None else None
    )
    state.val_transform = val_transform


def _get_diverse_sample_paths(limit: int = 8) -> list[Path]:
    """Return up to ``limit`` diverse sample image paths from the local test directory."""
    if state.test_dir is None or not state.test_dir.is_dir():
        return []

    files = sorted(
        (
            p
            for p in state.test_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        ),
        key=lambda p: p.name.lower(),
    )

    groups: dict[str, list[Path]] = {}
    for p in files:
        prefix = re.sub(r"\d+$", "", p.stem)
        groups.setdefault(prefix, []).append(p)

    selected: list[Path] = []
    round_idx = 0
    keys = sorted(groups.keys())
    while len(selected) < min(limit, len(files)):
        added = False
        for key in keys:
            items = groups[key]
            if round_idx < len(items):
                selected.append(items[round_idx])
                added = True
                if len(selected) == min(limit, len(files)):
                    break
        if not added:
            break
        round_idx += 1

    return selected


def _pretty_sample_label(filename: str) -> str:
    """Turn a filename like ``TomatoEarlyBlight1.JPG`` into a concise label."""
    stem = re.sub(r"\d+$", "", Path(filename).stem)
    spaced = re.sub(r"(?<!^)(?=[A-Z])", " ", stem)
    return " ".join(spaced.split())


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model once at server startup and clean up on shutdown."""
    _load_resources()
    yield
    state.model = None


app = FastAPI(
    title="Plant Disease Classifier API",
    version="1.0.0",
    lifespan=lifespan,
)

if STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/", include_in_schema=False)
async def serve_index() -> FileResponse:
    """Serve the Botanical Field Lab frontend."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.is_file():
        raise HTTPException(status_code=404, detail="Frontend index.html not found.")
    return FileResponse(index_path)


@app.get("/api/health")
async def health() -> JSONResponse:
    """Return loaded model metadata and runtime device status."""
    ready = state.model is not None
    return JSONResponse(
        status_code=200 if ready else 503,
        content={
            "status": "ok" if ready else "model_missing",
            "model_name": state.display_model_name,
            "model_id": state.model_name,
            "num_classes": state.num_classes,
            "image_size": state.image_size,
            "val_acc": round(state.val_acc, 6) if state.val_acc is not None else None,
            "val_macro_f1": (
                round(state.val_macro_f1, 4) if state.val_macro_f1 is not None else None
            ),
            "best_epoch": state.best_epoch,
            "device": state.device.type,
            "device_label": state.device_label,
        },
    )


@app.get("/api/samples")
async def list_samples() -> dict[str, Any]:
    """Return up to 8 diverse sample test image entries."""
    paths = _get_diverse_sample_paths(limit=8)
    return {
        "samples": [
            {
                "filename": p.name,
                "label": _pretty_sample_label(p.name),
                "url": f"/api/samples/{p.name}",
            }
            for p in paths
        ]
    }


@app.get("/api/samples/{filename}")
async def get_sample_image(filename: str) -> FileResponse:
    """Serve a validated sample image from the configured test directory."""
    if state.test_dir is None:
        raise HTTPException(status_code=404, detail="Sample test directory unavailable.")

    safe_name = Path(filename).name
    if safe_name != filename:
        raise HTTPException(status_code=400, detail="Invalid filename.")

    target = (state.test_dir / safe_name).resolve()
    if not target.is_file() or target.parent != state.test_dir:
        raise HTTPException(status_code=404, detail=f"Sample not found: {filename}")

    if target.suffix.lower() not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported sample image type.")

    return FileResponse(target)


@app.post("/api/predict")
async def predict(
    file: UploadFile | None = File(default=None),
    sample_name: str | None = Query(default=None),
    alpha: float = Query(default=1.0, ge=0.0, le=1.0),
) -> dict[str, Any]:
    """Run disease classification and Grad-CAM attribution on an uploaded or sample leaf.

    By default ``alpha=1.0`` returns the pure Grad-CAM heatmap PNG so the frontend can
    blend opacity interactively at 60fps against the original image.
    """
    if state.model is None or state.val_transform is None:
        raise HTTPException(
            status_code=503,
            detail="Model checkpoint not loaded. Run `python -m src.train` first.",
        )

    source_name = ""
    if file is not None and file.filename:
        ext = Path(file.filename).suffix.lower()
        if ext and ext not in _ALLOWED_UPLOAD_EXTS:
            raise HTTPException(
                status_code=400,
                detail="Unsupported image format. Please upload a JPG, JPEG, or PNG image.",
            )
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        try:
            with Image.open(io.BytesIO(raw_bytes)) as img:
                pil_image = img.convert("RGB")
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail="Invalid image file.") from exc
        source_name = file.filename
    elif sample_name:
        if state.test_dir is None:
            raise HTTPException(status_code=404, detail="Sample test directory unavailable.")
        safe_name = Path(sample_name).name
        if safe_name != sample_name:
            raise HTTPException(status_code=400, detail="Invalid sample name.")
        sample_path = (state.test_dir / safe_name).resolve()
        if not sample_path.is_file() or sample_path.parent != state.test_dir:
            raise HTTPException(status_code=404, detail=f"Sample not found: {sample_name}")
        with Image.open(sample_path) as img:
            pil_image = img.convert("RGB")
        source_name = safe_name
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide either an uploaded image file or a `sample_name` query parameter.",
        )

    # Preprocess and run thread-safe inference + Grad-CAM
    image_tensor = state.val_transform(pil_image)
    batch_tensor = image_tensor.unsqueeze(0).to(state.device)

    with state.lock:
        if state.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.no_grad():
            logits = state.model(batch_tensor)
            probs = logits.float().softmax(dim=1)[0]

        topk_vals, topk_idxs = torch.topk(probs, k=min(3, len(state.class_names)))
        top_idx_list = topk_idxs.cpu().tolist()
        top_val_list = topk_vals.cpu().tolist()
        top1_idx = int(top_idx_list[0])

        _, _, overlay_rgb = generate_gradcam_overlay(
            model=state.model,
            image_tensor=image_tensor,
            original_pil_image=pil_image,
            target_class=top1_idx,
            alpha=alpha,
        )

        if state.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

    top3_entries = []
    for idx, prob in zip(top_idx_list, top_val_list):
        species, condition, _ = _parse_class_label(state.class_names[int(idx)])
        top3_entries.append(
            {
                "species": species,
                "condition": condition,
                "confidence": round(float(prob), 6),
            }
        )

    top_species, top_condition, is_healthy = _parse_class_label(state.class_names[top1_idx])
    gradcam_pil = Image.fromarray(overlay_rgb)

    return {
        "source_name": source_name,
        "species": top_species,
        "condition": top_condition,
        "is_healthy": is_healthy,
        "confidence": round(float(top_val_list[0]), 6),
        "top3": top3_entries,
        "latency_ms": round(latency_ms, 1),
        "image_size": state.image_size,
        "original_b64": _pil_to_b64_png(pil_image),
        "gradcam_b64": _pil_to_b64_png(gradcam_pil),
    }
