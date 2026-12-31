"""Model architecture factory and checkpoint loading utilities.

Responsibilities (to be implemented in subsequent phases):
- Instantiate pretrained vision backbones via `timm` (e.g., `efficientnet_b0`).
- Replace/configure the classification head for the 38 plant disease classes.
- Support optional backbone freezing and staged fine-tuning helpers.
- Provide helpers to save and load trained model checkpoints cleanly.
"""
