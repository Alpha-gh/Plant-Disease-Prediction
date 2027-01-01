# Plant Disease Classification with Grad-CAM Explainability

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-CUDA%20AMP-EE4C2C?logo=pytorch&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Uvicorn-009688?logo=fastapi&logoColor=white)
![Val Macro-F1](https://img.shields.io/badge/Val%20Macro--F1-0.9996-2D5A3D)

Production-grade multi-class plant leaf disease classification pipeline built with PyTorch, `timm` (`efficientnet_b0`), and CUDA mixed precision across **38 crop–disease classes** — paired with dependency-free Grad-CAM explainability and a custom **FastAPI** diagnostic web app (*Botanical Field Lab*).

---

## Highlights

- **High Accuracy & Calibration:** Achieves **99.96% validation accuracy** and **0.9996 Macro-F1** with only **7 misclassifications out of 17,572** validation images and **0 cross-species errors**.
- **Efficient Backbone & Training:** Fine-tuned `efficientnet_b0` (**4.06M** parameters / `4,056,226`) with CUDA AMP, `AdamW`, `CosineAnnealingLR`, and `CrossEntropyLoss(label_smoothing=0.1)`.
- **Dependency-Free Grad-CAM:** Custom PyTorch forward/backward hooks targeting `timm`'s EfficientNet-B0 `model.conv_head` block (`model.bn2` post-BatchNorm/SiLU output fed into global average pooling) — no `opencv-python` required.
- **Interactive Web App (*Botanical Field Lab*):** Editorial herbarium UI served by FastAPI with drag-and-drop upload, clickable test leaves, a **live Grad-CAM comparison slider**, client-side heatmap opacity control, and Top-3 confidence bars.
- **Production Hardening:** Non-blocking inference via `asyncio.to_thread` + `threading.Lock`, strict hook & `.grad` cleanup (verified zero leaks across repeated requests), EXIF orientation normalization (`ImageOps.exif_transpose`), 10 MB upload cap (`HTTP 413`), corrupted-file rejection (`HTTP 400`), and path-traversal guards.

---

## Dataset

Credit: **New Plant Diseases Dataset (Augmented)** (Kaggle / PlantVillage-derived).

| Split | Images | Classes | Notes |
| ----- | -----: | ------: | ----- |
| Train | 70,295 | 38 | Balanced (`min=1,642`, `max=2,022`, `mean=1,849.9`) |
| Validation | 17,572 | 38 | Balanced (`min=410`, `max=505`, `mean=462.4`) |
| Test | 33 | — | Unlabeled flat folder (`test/test/`) for qualitative verification |

Because this dataset is **already pre-augmented**, training uses intentionally light online preprocessing: `Resize(224, 224)`, `RandomHorizontalFlip(p=0.5)`, and ImageNet normalization (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`).

---

## Model & Training Configuration

| Setting | Value |
| ------- | ----- |
| Backbone | `efficientnet_b0` (ImageNet-pretrained via `timm`, `drop_rate=0.2`) |
| Parameters | `4,056,226` (4.06M, all trainable) |
| Loss Function | `CrossEntropyLoss(label_smoothing=0.1)` |
| Optimizer | `AdamW(lr=3e-4, weight_decay=1e-4)` |
| Scheduler | `CosineAnnealingLR(T_max=15, eta_min=1e-6)` |
| Precision | CUDA Automatic Mixed Precision (`torch.amp.autocast` + `GradScaler`) |
| Batch Size / Input | `32` / `224 × 224` RGB |
| Early Stopping | `patience=4` on `val_macro_f1` (best: **Epoch 9**, stopped at **Epoch 13**) |
| Hardware | NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM) |

---

## Results & Visuals

| Metric | Value |
| ------ | ----- |
| Validation Accuracy | **99.96%** (`0.999602`) |
| Validation Macro-F1 | **0.9996** (`0.999595`) |
| Validation Weighted-F1 | **0.9996** (`0.999602`) |
| Misclassifications | **7 / 17,572** |
| Cross-Species Errors | **0** |
| Test Set Match | **33 / 33** (matched filename ground-truth crop & disease) |

> *Note:* Because training uses `label_smoothing=0.1`, optimal top-1 softmax probabilities naturally peak around **88–92%** rather than 99.9%.

### Training Curves
![Training Curves](assets/training_curves.png)

### Grad-CAM Explainability Showcase
Original test leaves paired with Grad-CAM attribution overlays, highlighting rust pustules, scab lesions, blight necrosis, and curled chlorotic leaves directly.

![Grad-CAM Explainability Grid](assets/gradcam_grid.png)

### Error Analysis (All 7 Misclassified Validation Samples)
![Misclassified Validation Samples](assets/misclassified_grid.png)

- **Zero cross-species errors:** All 7 mistakes occur strictly within the same crop species.
- **Within-species distribution:** **6 Tomato** and **1 Corn** fine-grained confusions (e.g., *Target Spot* ↔ *Spider Mites*, *Late Blight* ↔ *Early Blight*, *Gray Leaf Spot* → *Northern Leaf Blight*).
- **Apparent label noise:** One sample labeled `Tomato___Late_blight` (`...___GH_HL Leaf 170.JPG`) visually appears healthy and was predicted `Tomato___healthy` at **89.49%** confidence.

<details>
<summary><strong>View Full 38×38 Validation Confusion Matrix</strong></summary>

![Validation Confusion Matrix](assets/confusion_matrix.png)

</details>

---

## Project Structure

```text
Plant-Disease-Prediction/
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI backend, lifespan model loader & hardened API
│   └── static/
│       ├── app.js               # Interactive Grad-CAM slider, AbortController & API client
│       ├── index.html           # Botanical Field Lab editorial herbarium UI
│       └── styles.css           # Archival paper design system
├── assets/
│   ├── confusion_matrix.png     # 38×38 validation confusion matrix (optimized PNG)
│   ├── gradcam_grid.png         # Original vs. Grad-CAM showcase grid (optimized PNG)
│   ├── misclassified_grid.png   # All 7 validation errors grid (optimized PNG)
│   └── training_curves.png      # Loss, accuracy & Macro-F1 curves (optimized PNG)
├── configs/
│   └── config.yaml              # Dataset paths & training hyperparameters
├── outputs/
│   └── .gitkeep                 # Untracked checkpoints, CSVs & generated reports
├── src/
│   ├── __init__.py
│   ├── dataset.py               # Transforms, FlatImageDataset, DataLoaders & sanity check
│   ├── evaluate.py              # Validation metrics, confusion matrix, errors & test inference
│   ├── gradcam.py               # Dependency-free Grad-CAM hooks & overlay generator
│   ├── model.py                 # timm backbone factory & parameter counter
│   ├── train.py                 # AMP training loop, checkpointing & early stopping
│   └── utils.py                 # Shared seeding, config, labels, sampling & checkpoint loader
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Quickstart

```bash
# 1. Clone the repository
git clone https://github.com/Alpha-gh/Plant-Disease-Prediction.git
cd Plant-Disease-Prediction

# 2. Create and activate a virtual environment
python -m venv .venv
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

# 3. Install dependencies (install CUDA PyTorch wheel matching your GPU first if needed)
pip install -r requirements.txt

# 4. Configure dataset paths in configs/config.yaml
#    (Update train_dir, valid_dir, and test_dir to point to your local Kaggle extract.)

# 5. Run data pipeline sanity check
python -m src.dataset

# 6. Smoke test (optional: 1 epoch, 5 train batches, 2 val batches)
python -m src.train --smoke-test

# 7. Train the full model (saves outputs/best_model.pth)
python -m src.train

# 8. Evaluate on validation set, run error analysis & predict test images
python -m src.evaluate

# 9. Generate the Grad-CAM explainability showcase grid
python -m src.gradcam

# 10. Launch the interactive web app
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000** in your browser once Uvicorn starts.

---

## License & Attribution

- **Code:** Released under the [MIT License](https://opensource.org/licenses/MIT).
- **Dataset:** *New Plant Diseases Dataset (Augmented)* from Kaggle (originally derived from the PlantVillage dataset). Please refer to the original dataset page for data usage and citation terms.
