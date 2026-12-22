"""Vectorised NumPy data augmentation for image batches (N, C, H, W)."""
import numpy as np


def random_shift(x, max_shift, rng):
    """Translate each image by up to max_shift pixels (zero padding), no pixel loops."""
    n, c, h, w = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (max_shift, max_shift), (max_shift, max_shift)))
    dy = rng.integers(0, 2 * max_shift + 1, size=n)
    dx = rng.integers(0, 2 * max_shift + 1, size=n)
    rows = dy[:, None] + np.arange(h)[None, :]  # (N, H)
    cols = dx[:, None] + np.arange(w)[None, :]  # (N, W)
    ni = np.arange(n)[:, None, None, None]
    ci = np.arange(c)[None, :, None, None]
    return xp[ni, ci, rows[:, None, :, None], cols[:, None, None, :]]


def random_brightness_contrast(x, rng, brightness=0.2, contrast=0.2):
    """Per-image multiplicative contrast and additive brightness jitter."""
    n = x.shape[0]
    c_scale = 1.0 + rng.uniform(-contrast, contrast, size=(n, 1, 1, 1))
    b_shift = rng.uniform(-brightness, brightness, size=(n, 1, 1, 1))
    mean = x.mean(axis=(1, 2, 3), keepdims=True)
    return (x - mean) * c_scale + mean + b_shift


def augment(x, rng, max_shift=2):
    """Shift plus brightness/contrast jitter. Horizontal flips are not used: they
    change the meaning of many signs (e.g. left and right turns)."""
    return random_brightness_contrast(random_shift(x, max_shift, rng), rng)
