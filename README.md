# Botanical Field Lab — Plant Disease Classification

![PyTorch](https://img.shields.io/badge/PyTorch-2.x%20CUDA-EE4C2C?logo=pytorch&logoColor=white)
![Model](https://img.shields.io/badge/Backbone-EfficientNet--B0-2563EB)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)

Production-style multi-class plant leaf disease classification pipeline built with PyTorch, `timm` (`efficientnet_b0`), and CUDA mixed precision (AMP) across **38 crop–disease classes**. Includes full validation evaluation, error analysis, test-set inference, **dependency-free Grad-CAM explainability**, and a bespoke **FastAPI + HTML/CSS/JS** diagnostic workbench (*Botanical Field Lab*).

---

## Dataset

- **Source:** New Plant Diseases Dataset (Augmented) (Kaggle)
- **Size:** **87,867** labeled images across **38 classes** (70,295 train / 17,572 validation) + **33** unlabeled test images
- **Balance:** Near-uniform class distribution (train: 1,642–2,022 per class, mean 1,849.9; valid: 410–505 per class, mean 462.4)
- **Note:** Raw dataset files live outside version control (`../plant/`) and are configured via [`configs/config.yaml`](configs/config.yaml).

---

## Results

Trained on an NVIDIA GeForce RTX 5070 Laptop GPU (8 GB VRAM) using `AdamW` (`lr=3e-4`, `weight_decay=1e-4`), `CosineAnnealingLR`, `CrossEntropyLoss(label_smoothing=0.1)`, CUDA AMP, and early stopping (`patience=4`, best checkpoint at **Epoch 9**).

| Model | Parameters | Val Accuracy | Val Macro-F1 | Val Weighted-F1 | Misclassified | Test Match* |
| ----- | ---------- | ------------ | ------------ | --------------- | ------------- | ----------- |
| `efficientnet_b0` | **4.06M** (`4,056,226`) | **99.96%** | **0.9996** | **0.9996** | **7 / 17,572** | **33 / 33** |

*\*Test images are unlabeled in the directory structure; all 33 predictions matched the crop/disease indicated in their filenames. Because training used `label_smoothing=0.1`, top-1 softmax probabilities naturally peak around ~88–92% rather than 99.9%.*

---

## Visuals & Explainability

### Training Curves
![Training Curves](assets/training_curves.png)

### Grad-CAM Explainability Showcase
Dependency-free PyTorch Grad-CAM hooks (`model.bn2`, the post-BatchNorm / post-SiLU output of EfficientNet-B0's final `conv_head` block fed into global average pooling) localize predictions directly onto disease symptoms such as rust pustules, scab lesions, blight necrosis, and curled chlorotic leaves.

![Grad-CAM Explainability Grid](assets/gradcam_grid.png)

### Error Analysis (All 7 Misclassified Validation Samples)
![Misclassified Validation Samples](assets/misclassified_grid.png)

**Key Error Analysis Insights:**
- **Zero cross-species errors:** Every single misclassification stays within the same crop species.
- **Fine-grained within-species confusions:** 6 Tomato and 1 Corn errors (e.g., *Target Spot* ↔ *Spider Mites*, *Late Blight* ↔ *Early Blight*, *Gray Leaf Spot* → *Northern Leaf Blight*).
- **Label noise:** One validation sample labeled `Tomato___Late_blight` (`...___GH_HL Leaf 170.JPG`) visually appears healthy and was predicted `Tomato___healthy` at 89.49% confidence.

### Full 38×38 Confusion Matrix
![Validation Confusion Matrix](assets/confusion_matrix.png)

---

## Interactive Web App (Botanical Field Lab)

A fast, archival-editorial web workbench served directly by **FastAPI**:
- Drag-and-drop leaf upload or one-click reference test specimens
- **Interactive Grad-CAM comparison slider** (original leaf underneath, draggable split handle, mouse/touch/keyboard accessible)
- Real-time client-side **heatmap opacity control** (60fps, zero server round-trips)
- Clean Top-3 differential breakdown with animated confidence bars and inference latency telemetry

---

## Repository Structure

```text
Plant-Disease-Prediction/
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI backend & inference/Grad-CAM endpoints
│   └── static/
│       ├── app.js               # Interactive comparison slider & API client
│       ├── index.html           # Editorial herbarium diagnostic workbench
│       └── styles.css           # Custom warm archival design system
├── assets/
│   ├── confusion_matrix.png     # Curated tracked evaluation visuals
│   ├── gradcam_grid.png
│   ├── misclassified_grid.png
│   └── training_curves.png
├── configs/
│   └── config.yaml              # Dataset paths & hyperparameters
├── outputs/
│   └── .gitkeep                 # Untracked checkpoints, CSVs, and generated plots
├── src/
│   ├── __init__.py
│   ├── dataset.py               # Transforms, FlatImageDataset, DataLoaders, sanity check
│   ├── evaluate.py              # Validation metrics, confusion matrix, error analysis, test inference
│   ├── gradcam.py               # Dependency-free Grad-CAM class & overlay generator
│   ├── model.py                 # timm backbone factory & parameter counter
│   ├── train.py                 # AMP training loop, checkpointing, early stopping
│   └── utils.py                 # Reproducible seeding & YAML config loader
├── .gitignore
├── README.md
└── requirements.txt
```

---

## Quickstart

Run all commands from inside `Plant-Disease-Prediction/` (using `../env1/Scripts/python.exe` on Windows or your active virtual environment):

```powershell
# 1. Install dependencies (ensure CUDA PyTorch wheel matches your GPU driver)
..\env1\Scripts\python.exe -m pip install -r requirements.txt

# 2. Data pipeline sanity check (saves outputs/class_to_idx.json & outputs/sample_batch.png)
..\env1\Scripts\python.exe -m src.dataset

# 3. Smoke test (1 epoch, 5 train batches, 2 val batches)
..\env1\Scripts\python.exe -m src.train --smoke-test

# 4. Full training (15 epochs max, early stopping patience=4)
..\env1\Scripts\python.exe -m src.train

# 5. Full validation evaluation, error analysis & test inference
..\env1\Scripts\python.exe -m src.evaluate

# 6. Generate Grad-CAM explainability showcase grid
..\env1\Scripts\python.exe -m src.gradcam

# 7. Launch the Botanical Field Lab web app
..\env1\Scripts\uvicorn.exe app.main:app --reload
```

Then open **http://127.0.0.1:8000** in your browser.
