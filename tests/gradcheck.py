"""Numerical gradient checking helpers."""
import numpy as np


def numerical_grad(f, x, eps=1e-6):
    """Central differences of a scalar function f() w.r.t. the array x (in place)."""
    grad = np.zeros_like(x)
    it = np.nditer(x, flags=["multi_index"])
    for _ in it:
        i = it.multi_index
        old = x[i]
        x[i] = old + eps
        fp = f()
        x[i] = old - eps
        fm = f()
        x[i] = old
        grad[i] = (fp - fm) / (2 * eps)
    return grad


def rel_error(a, b):
    """Elementwise relative error max(|a-b| / max(|a|+|b|, 1e-8))."""
    return np.max(np.abs(a - b) / np.maximum(np.abs(a) + np.abs(b), 1e-8))
