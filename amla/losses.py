"""Softmax cross-entropy (numerically stable) and L2 regularisation."""
import numpy as np


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def softmax_with_cross_entropy(logits, y):
    """Mean cross-entropy over the batch and its gradient w.r.t. logits.

    Uses log-sum-exp so large logits do not overflow.
    Returns (loss, dlogits) with dlogits = (p - onehot(y)) / N.
    """
    n = logits.shape[0]
    z = logits - logits.max(axis=1, keepdims=True)
    log_norm = np.log(np.exp(z).sum(axis=1, keepdims=True))
    log_p = z - log_norm
    loss = -log_p[np.arange(n), y].mean()
    dlogits = np.exp(log_p)
    dlogits[np.arange(n), y] -= 1.0
    dlogits /= n
    return loss, dlogits


def l2_penalty(params, lam):
    """Add lam * sum(W^2) / 2 to the loss of the weight matrices and its gradient.

    Only parameters with ndim == 2 (weights, not biases or BatchNorm scales) are
    regularised. Returns the penalty value; gradients are added to Param.grad.
    """
    total = 0.0
    for p in params:
        if p.value.ndim == 2:
            total += 0.5 * lam * np.sum(p.value ** 2)
            p.grad += lam * p.value
    return total
