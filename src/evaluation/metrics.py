"""Ignore-aware segmentation metrics for ORBITRA (Task 2.2).

All metrics exclude pixels whose target label is ``IGNORE_INDEX`` (255)
— padding, nodata-derived and otherwise invalid pixels never contribute.

Averaging policy (documented):
- Per-class IoU / precision / recall are computed independently.
- ``mean_iou`` averages per-class IoU over classes that have a non-empty
  union (present in prediction or target). A class absent from both
  gets IoU = NaN and is excluded from the mean; if no class has a
  union, mIoU is NaN. This avoids silently scoring absent classes as 0
  or 1.
"""

from __future__ import annotations

import numpy as np

IGNORE_INDEX = 255


def _valid_mask(labels: np.ndarray, ignore: int = IGNORE_INDEX) -> np.ndarray:
    return labels != ignore


def confusion_matrix(logits: np.ndarray, labels: np.ndarray,
                     num_classes: int = 4, ignore: int = IGNORE_INDEX) -> np.ndarray:
    """(C,C) confusion matrix over valid pixels only.

    ``logits``: (N,C,H,W) or (C,H,W) — argmax is taken over channel axis.
    ``labels``: (N,H,W) or (H,W) integer class ids.
    """
    pred = np.argmax(logits, axis=1) if logits.ndim == 4 else np.argmax(logits, axis=0)
    if logits.ndim == 4:
        labels = np.asarray(labels)
        if labels.ndim == 3 and labels.shape[0] == 1:
            labels = labels[0]
    pred = np.asarray(pred).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    valid = labels != ignore
    pred, labels = pred[valid], labels[valid]
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    ok = (pred >= 0) & (pred < num_classes) & (labels >= 0) & (labels < num_classes)
    np.add.at(cm, (labels[ok], pred[ok]), 1)
    return cm


def segmentation_metrics(logits: np.ndarray, labels: np.ndarray,
                         num_classes: int = 4, ignore: int = IGNORE_INDEX) -> dict:
    """Per-class IoU/precision/recall + mIoU + confusion matrix.

    Returns a dict with numpy arrays keyed ``iou``, ``precision``,
    ``recall`` (length C, NaN where undefined), scalars ``miou``,
    ``pixel_accuracy``, and the ``confusion_matrix``.
    """
    cm = confusion_matrix(logits, labels, num_classes, ignore)
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0) - tp      # predicted class, wrong true class
    fn = cm.sum(axis=1) - tp      # true class, missed
    union = tp + fp + fn

    iou = np.where(union > 0, tp / np.maximum(union, 1), np.nan)
    precision = np.where(tp + fp > 0, tp / np.maximum(tp + fp, 1), np.nan)
    recall = np.where(tp + fn > 0, tp / np.maximum(tp + fn, 1), np.nan)

    present = union > 0
    miou = float(np.nanmean(iou[present])) if present.any() else float("nan")
    total = cm.sum()
    acc = float(np.trace(cm) / total) if total else float("nan")

    return {
        "iou": iou, "precision": precision, "recall": recall,
        "miou": miou, "pixel_accuracy": acc,
        "confusion_matrix": cm,
        "n_valid_pixels": int(total),
    }


def soft_dice_loss(logits: np.ndarray, labels: np.ndarray,
                   num_classes: int = 4, ignore: int = IGNORE_INDEX,
                   eps: float = 1e-6) -> "float":
    """Soft-Dice loss averaged over classes present in the batch.

    ``logits``: (N,C,H,W) float tensor/array; ``labels``: (N,H,W) int.
    Accepts torch tensors (used in training) or numpy arrays.
    """
    import torch
    import torch.nn.functional as F

    if isinstance(logits, np.ndarray):
        logits = torch.from_numpy(logits)
    if isinstance(labels, np.ndarray):
        labels = torch.from_numpy(labels.astype(np.int64))

    probs = F.softmax(logits, dim=1)
    valid = labels != ignore
    valid_f = valid.unsqueeze(1).float()
    probs = probs * valid_f                       # ignored px contribute nothing
    oh = F.one_hot(labels.clamp(0, num_classes - 1), num_classes).permute(0, 3, 1, 2).float()
    oh = oh * valid_f
    dims = (0, 2, 3)
    inter = (probs * oh).sum(dims)
    denom = probs.sum(dims) + oh.sum(dims)
    dice = (2 * inter + eps) / (denom + eps)
    present = oh.sum(dims) > 0                      # classes present in targets
    return 1.0 - dice[present].mean()
