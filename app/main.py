"""FastAPI backend serving the Plant Disease Classifier & Grad-CAM workbench."""

from __future__ import annotations

import asyncio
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
from PIL import Image, ImageOps, UnidentifiedImageError

from src.dataset import IMAGE_EXTENSIONS, get_transforms
from src.gradcam import generate_gradcam_overlay
from src.utils import (
    format_model_name,
    load_checkpoint_model,
    load_config,
    parse_class_label,
    select_diverse_paths,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
STATIC_DIR = Path(__file__).resolve().parent / "static"
CONFIG_PATH = REPO_ROOT / "configs" / "config.yaml"
CHECKPOINT_PATH = REPO_ROOT / "outputs" / "best_model.pth"

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB upload cap
_ALLOWED_UPLOAD_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
_JPEG_QUALITY = 88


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


def _pil_to_b64_jpeg(image: Image.Image) -> str:
    """Encode an RGB PIL Image as a compact base64 JPEG string."""
    buffer = io.BytesIO()
    image.convert("RGB").save(
        buffer,
        format="JPEG",
        quality=_JPEG_QUALITY,
        optimize=True,
    )
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def _open_normalized_rgb(source: io.BytesIO | Path) -> Image.Image:
    """Decode an image and apply EXIF orientation transpose before converting to RGB."""
    with Image.open(source) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


def _resolve_sample_path(filename: str) -> Path:
    """Validate ``filename`` against path traversal and resolve inside ``test_dir``."""
    if state.test_dir is None:
        raise HTTPException(status_code=404, detail="Sample test directory unavailable.")

    if (
        not filename
        or Path(filename).name != filename
        or ".." in filename
        or ":" in filename
    ):
        raise HTTPException(status_code=400, detail="Invalid filename.")

    test_root = state.test_dir.resolve()
    target = (test_root / filename).resolve()
    if not target.is_relative_to(test_root):
        raise HTTPException(status_code=400, detail="Invalid filename.")

    if target.suffix.lower() not in IMAGE_EXTENSIONS:
        raise HTTPException(status_code=400, detail="Unsupported sample image type.")

    if not target.is_file():
        raise HTTPException(status_code=404, detail=f"Sample not found: {filename}")

    return target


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
    model, checkpoint = load_checkpoint_model(CHECKPOINT_PATH, device)

    image_size = int(checkpoint["image_size"])
    _, val_transform = get_transforms(image_size)
    model_name = str(checkpoint["model_name"])

    state.model = model
    state.device = device
    state.device_label = (
        f"CUDA · {torch.cuda.get_device_name(0)}" if device.type == "cuda" else "CPU"
    )
    state.model_name = model_name
    state.display_model_name = format_model_name(model_name)
    state.num_classes = int(checkpoint["num_classes"])
    state.class_names = list(checkpoint["class_names"])
    state.image_size = image_size
    state.val_acc = float(checkpoint["val_acc"]) if checkpoint.get("val_acc") is not None else None
    state.val_macro_f1 = (
        float(checkpoint["val_macro_f1"]) if checkpoint.get("val_macro_f1") is not None else None
    )
    state.best_epoch = int(checkpoint["epoch"]) if checkpoint.get("epoch") is not None else None
    state.val_transform = val_transform


def _run_prediction_sync(
    pil_image: Image.Image,
    alpha: float,
) -> tuple[list[int], list[float], Image.Image, float]:
    """Run thread-safe GPU inference and Grad-CAM outside the asyncio event loop."""
    assert state.model is not None and state.val_transform is not None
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

        _, _, overlay_rgb = generate_gradcam_overlay(
            model=state.model,
            image_tensor=image_tensor,
            original_pil_image=pil_image,
            target_class=int(top_idx_list[0]),
            alpha=alpha,
        )

        if state.device.type == "cuda":
            torch.cuda.synchronize()
        latency_ms = (time.perf_counter() - t0) * 1000.0

    return top_idx_list, top_val_list, Image.fromarray(overlay_rgb), latency_ms


def _pretty_sample_label(filename: str) -> str:
    """Turn a filename like ``TomatoEarlyBlight1.JPG`` into a concise label."""
    stem = re.sub(r"\d+$", "", Path(filename).stem)
    return " ".join(re.sub(r"(?<!^)(?=[A-Z])", " ", stem).split())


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
            "val_macro_f1": round(state.val_macro_f1, 4) if state.val_macro_f1 is not None else None,
            "best_epoch": state.best_epoch,
            "device": state.device.type,
            "device_label": state.device_label,
        },
    )


@app.get("/api/samples")
async def list_samples() -> dict[str, Any]:
    """Return up to 8 diverse sample test image entries."""
    if state.test_dir is None or not state.test_dir.is_dir():
        return {"samples": []}

    all_files = [
        p for p in state.test_dir.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ]
    selected = select_diverse_paths(all_files, limit=8)
    return {
        "samples": [
            {
                "filename": p.name,
                "label": _pretty_sample_label(p.name),
                "url": f"/api/samples/{p.name}",
            }
            for p in selected
        ]
    }


@app.get("/api/samples/{filename}")
async def get_sample_image(filename: str) -> FileResponse:
    """Serve a validated sample image from the configured test directory."""
    return FileResponse(_resolve_sample_path(filename))


@app.post("/api/predict")
async def predict(
    file: UploadFile | None = File(default=None),
    sample_name: str | None = Query(default=None),
    alpha: float = Query(default=1.0, ge=0.0, le=1.0),
) -> dict[str, Any]:
    """Classify an uploaded or sample leaf image and return Grad-CAM attribution."""
    if state.model is None or state.val_transform is None:
        raise HTTPException(
            status_code=503,
            detail="Model checkpoint not loaded. Run `python -m src.train` first.",
        )

    if file is not None:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Uploaded file is missing a filename.")
        ext = Path(file.filename).suffix.lower()
        if ext and ext not in _ALLOWED_UPLOAD_EXTS:
            raise HTTPException(
                status_code=400,
                detail="Unsupported image format. Please upload a JPG, JPEG, or PNG image.",
            )
        raw_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty.")
        if len(raw_bytes) > MAX_UPLOAD_BYTES:
            raise HTTPException(
                status_code=413,
                detail="Uploaded image exceeds the 10 MB size limit.",
            )
        try:
            pil_image = _open_normalized_rgb(io.BytesIO(raw_bytes))
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail="Invalid or corrupted image file.") from exc
        source_name = Path(file.filename).name
    elif sample_name is not None:
        sample_path = _resolve_sample_path(sample_name)
        try:
            pil_image = _open_normalized_rgb(sample_path)
        except (UnidentifiedImageError, OSError) as exc:
            raise HTTPException(status_code=400, detail="Unable to read sample image.") from exc
        source_name = sample_path.name
    else:
        raise HTTPException(
            status_code=400,
            detail="Provide either an uploaded image file or a `sample_name` query parameter.",
        )

    top_idx_list, top_val_list, gradcam_pil, latency_ms = await asyncio.to_thread(
        _run_prediction_sync,
        pil_image,
        alpha,
    )

    top3_entries = []
    for idx, prob in zip(top_idx_list, top_val_list):
        species, condition, _ = parse_class_label(state.class_names[int(idx)])
        top3_entries.append(
            {
                "species": species,
                "condition": condition,
                "confidence": round(float(prob), 6),
            }
        )

    top_species, top_condition, is_healthy = parse_class_label(state.class_names[int(top_idx_list[0])])

    return {
        "source_name": source_name,
        "species": top_species,
        "condition": top_condition,
        "is_healthy": is_healthy,
        "confidence": round(float(top_val_list[0]), 6),
        "top3": top3_entries,
        "latency_ms": round(latency_ms, 1),
        "image_size": state.image_size,
        "image_mime": "image/jpeg",
        "original_b64": _pil_to_b64_jpeg(pil_image),
        "gradcam_b64": _pil_to_b64_jpeg(gradcam_pil),
    }
