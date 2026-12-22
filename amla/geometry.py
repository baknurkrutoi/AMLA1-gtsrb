"""Linear regions of fully connected ReLU networks (B4).

A ReLU network is piecewise affine. Two inputs lie in the same linear region
iff they have the same activation pattern (the on/off state of every hidden unit).
"""
import numpy as np

from amla.layers import FullyConnected, ReLU


def activation_patterns(layers, X):
    """Boolean matrix (N, total_hidden) with the on/off state of every ReLU unit."""
    pats = []
    h = X
    for layer in layers:
        if isinstance(layer, FullyConnected):
            h = h @ layer.W.value + layer.b.value
        elif isinstance(layer, ReLU):
            mask = h > 0
            pats.append(mask)
            h = h * mask
        else:
            raise TypeError(f"unsupported layer {type(layer).__name__}")
    return np.concatenate(pats, axis=1)


def count_regions(layers, X):
    """Number of distinct activation patterns among the sample points X.

    On a grid this is a lower bound for the true number of regions: a tiny region
    between grid points can be missed.
    """
    pats = activation_patterns(layers, X)
    packed = np.packbits(pats, axis=1)
    return len(np.unique(packed, axis=0)), pats


def region_affine_map(layers, x0):
    """Affine map (A, c) with f(x) = x @ A + c valid in the region containing x0.

    Built from the weights and the activation pattern at x0:
    FC layer (W, b): A <- A W, c <- c W + b; ReLU with mask m: A <- A diag(m), c <- c * m.
    """
    d = x0.shape[0]
    A = np.eye(d)
    c = np.zeros(d)
    h = x0[None, :]
    for layer in layers:
        if isinstance(layer, FullyConnected):
            A = A @ layer.W.value
            c = c @ layer.W.value + layer.b.value
            h = h @ layer.W.value + layer.b.value
        elif isinstance(layer, ReLU):
            m = (h[0] > 0).astype(float)
            A = A * m[None, :]
            c = c * m
            h = h * (h > 0)
    return A, c


def forward(layers, X):
    """Plain inference through FC and ReLU layers (no caching)."""
    h = X
    for layer in layers:
        if isinstance(layer, FullyConnected):
            h = h @ layer.W.value + layer.b.value
        else:
            h = np.maximum(h, 0.0)
    return h
