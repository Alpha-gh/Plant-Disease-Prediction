"""Model evaluation, error analysis, and test inference pipeline.

Responsibilities (to be implemented in subsequent phases):
- Load a trained checkpoint and run evaluation on the validation split.
- Compute classification metrics (accuracy, macro/weighted precision, recall, F1).
- Generate and save confusion matrices and per-class classification reports.
- Run batch inference on unlabeled test images and export predictions.
- Persist structured evaluation metrics (JSON/CSV) under the outputs directory.
"""
