"""Dataset loading, preprocessing, and augmentation pipeline.

Responsibilities (to be implemented in subsequent phases):
- Build torchvision / PyTorch ImageFolder datasets for train and valid splits.
- Provide a dedicated dataset class for unlabeled images in the flat test directory.
- Define reproducible train/eval image transforms aligned with pretrained model stats.
- Construct configured DataLoader instances (batch size, workers, shuffling, pinning).
- Expose class-to-index and index-to-class mappings for training and inference.
"""
