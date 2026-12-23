"""Approved geometric augmentation for ORBITRA (Task 2.2).

NumPy-only flips and 90-degree rotations applied IDENTICALLY to the
image tensor and the label mask. Masks keep their original class IDs;
ignore-index 255 is preserved (rot90/flips never alter pixel values).
No interpolation is ever applied to labels.
"""

from __future__ import annotations

import numpy as np


def random_geometric_aug(image: np.ndarray, mask: np.ndarray,
                         rng: np.random.Generator,
                         flip_prob: float = 0.5,
                         rot90_prob: float = 0.5) -> tuple[np.ndarray, np.ndarray]:
    """Apply random D4 transforms to ``(C,H,W)`` image and ``(H,W)`` mask.

    Parameters
    ----------
    image:
        Float array ``(C, H, W)`` (channel-first, e.g. prepare_unet output).
    mask:
        Integer array ``(H, W)`` with class ids 0-3 and 255 ignore.
    rng:
        ``numpy.random.Generator`` — pass a seeded generator for
        reproducibility.
    flip_prob / rot90_prob:
        Independent probabilities for applying a flip and a k*90 deg
        rotation. Set to 0.0 to disable.

    Returns
    -------
    (image, mask) — new arrays, same shapes and dtypes.
    """
    img = np.asarray(image)
    m = np.asarray(mask)
    if img.ndim != 3 or m.shape != img.shape[1:]:
        raise ValueError(f"shape mismatch: image {img.shape} vs mask {m.shape}")

    # horizontal / vertical flips (independent coin flips)
    if rng.random() < flip_prob:
        img = img[:, :, ::-1]
        m = m[:, ::-1]
    if rng.random() < flip_prob:
        img = img[:, ::-1, :]
        m = m[::-1, :]

    # k * 90-degree rotation about axes (1, 2) for image, (0, 1) for mask
    if rng.random() < rot90_prob:
        k = int(rng.integers(1, 4))  # 1..3 quarter turns
        img = np.rot90(img, k, axes=(1, 2))
        m = np.rot90(m, k, axes=(0, 1))

    return np.ascontiguousarray(img), np.ascontiguousarray(m)


def identity_aug(image: np.ndarray, mask: np.ndarray,
                 rng: np.random.Generator | None = None,
                 **_kwargs) -> tuple[np.ndarray, np.ndarray]:
    """No-op augmentation (used for validation/test and ablations)."""
    return np.asarray(image), np.asarray(mask)
