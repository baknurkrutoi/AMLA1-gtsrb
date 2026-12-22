"""B3.1: the B1 network rebuilt in PyTorch with the NumPy weights copied in.

Same batch, float64, training-mode BatchNorm and the same dropout mask:
outputs, loss and all gradients must agree to 1e-6.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amla.config import variant  # noqa: E402
from amla.layers import BatchNorm1d, Dropout, FullyConnected, ReLU, Sequential  # noqa: E402
from amla.losses import softmax_with_cross_entropy  # noqa: E402


class FixedDropout(nn.Module):
    def __init__(self, mask):
        super().__init__()
        self.mask = mask

    def forward(self, x):
        return x * self.mask


def test_matches_torch():
    v = variant()
    s, h, n = v["s"], v["H"], 64
    rng = np.random.default_rng(s)
    drop = Dropout(0.3, rng)
    drop.fixed_mask = (rng.random((n, h)) >= 0.3) / 0.7
    net = Sequential([
        FullyConnected(3072, h, rng), BatchNorm1d(h), ReLU(), drop,
        FullyConnected(h, h, rng), BatchNorm1d(h), ReLU(), FullyConnected(h, 43, rng),
    ])
    tnet = nn.Sequential(
        nn.Linear(3072, h), nn.BatchNorm1d(h), nn.ReLU(), FixedDropout(torch.tensor(drop.fixed_mask)),
        nn.Linear(h, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Linear(h, 43),
    ).double().train()

    pairs = list(zip(net.params(), tnet.parameters()))
    with torch.no_grad():
        for p, q in pairs:  # Linear stores W transposed relative to our layer
            q.copy_(torch.tensor(p.value.T if p.value.ndim == 2 else p.value))

    x = rng.random((n, 3072)) - 0.5
    y = rng.integers(0, 43, n)
    out = net.forward(x)
    loss, dz = softmax_with_cross_entropy(out, y)
    net.zero_grad()
    dx = net.backward(dz)

    xt = torch.tensor(x, requires_grad=True)
    out_t = tnet(xt)
    loss_t = F.cross_entropy(out_t, torch.tensor(y))
    loss_t.backward()

    diffs = {"output": np.abs(out - out_t.detach().numpy()).max(),
             "loss": abs(loss - loss_t.item()),
             "dx": np.abs(dx - xt.grad.numpy()).max()}
    for i, (p, q) in enumerate(pairs):
        g = q.grad.numpy()
        diffs[f"param{i}.{p.name}"] = np.abs(p.grad - (g.T if g.ndim == 2 else g)).max()
    for name, diff in diffs.items():
        print(f"  {name:16s} max abs diff {diff:.1e}")
    assert max(diffs.values()) < 1e-6, diffs


if __name__ == "__main__":
    test_matches_torch()
    print("ok test_matches_torch")
