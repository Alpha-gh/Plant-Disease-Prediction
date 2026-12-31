# Plant Disease Classification (PyTorch)

Production-grade multi-class plant leaf disease classification built with PyTorch and `timm`.

## Overview

This project trains, evaluates, and explains deep vision models (default: `efficientnet_b0`) to identify **38 plant crop–disease classes** (including healthy leaves), with a modular pipeline designed for reproducibility, error analysis, Grad-CAM explainability, and future web inference deployment.

> **Current status:** Phase 1 — Repository & Environment Setup complete.

## Dataset

- **Name:** New Plant Diseases Dataset (Augmented) (Kaggle)
- **Classes:** 38 classes across crop and disease categories (train and validation splits).
- **Test Set:** 33 unlabeled sample images in a flat `test/test/` directory.
- **Note:** The raw dataset lives outside this repository (`../plant/`) and is excluded from version control via `.gitignore`. Paths are configured in `configs/config.yaml`.

## Repository Structure

```text
Plant-Disease-Prediction/
├── app/
│   └── __init__.py          # Placeholder for future inference web app
├── configs/
│   └── config.yaml          # Dataset paths and default hyperparameters
├── outputs/
│   └── .gitkeep             # Saved checkpoints, metrics, and Grad-CAM visuals
├── src/
│   ├── __init__.py
│   ├── dataset.py           # Dataset, transforms, and DataLoader pipeline
│   ├── evaluate.py          # Validation metrics, confusion matrix, test inference
│   ├── gradcam.py           # Grad-CAM heatmap generation and visualization
│   ├── model.py             # timm backbone factory and checkpoint utilities
│   ├── train.py             # Training and validation loop orchestration
│   └── utils.py             # Seeding and YAML configuration helpers
├── .gitignore
├── README.md
└── requirements.txt
```

## Setup

Use the existing virtual environment (`../env1/`) and install project dependencies:

```powershell
..\env1\Scripts\python.exe -m pip install -r requirements.txt
```

## Results & Explainability

*To be populated after training and evaluation phases.*

### Validation Metrics

| Model | Accuracy | Macro F1 | Weighted F1 | Best Epoch |
| ----- | -------- | -------- | ----------- | ---------- |
| `efficientnet_b0` | _TBD_ | _TBD_ | _TBD_ | _TBD_ |

### Grad-CAM Visuals

*Representative Grad-CAM attribution overlays will be added here after Phase 4.*
