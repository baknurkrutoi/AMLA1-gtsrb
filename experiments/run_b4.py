"""B4: linear regions of ReLU MLPs trained on make_moons.

Usage: python experiments/run_b4.py
Writes b4_regions.png, b4_region_counts.png, b4_region_counts.csv and log rows.
"""
import csv
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.datasets import make_moons  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amla.config import variant  # noqa: E402
from amla.geometry import activation_patterns, forward, region_affine_map  # noqa: E402
from amla.layers import FullyConnected, ReLU, Sequential  # noqa: E402
from amla.optim import Adam  # noqa: E402
from amla.train import append_experiment, train  # noqa: E402

S = variant()["s"]
OUT = "experiments"
NETS = {"1x8": [8], "1x32": [32], "1x128": [128], "2x16": [16, 16]}
EPOCHS = 200
CHECKPOINTS = [0, 1, 5, 20, EPOCHS]


def build(widths, rng):
    layers, n_in = [], 2
    for w in widths:
        layers += [FullyConnected(n_in, w, rng), ReLU()]
        n_in = w
    return Sequential(layers + [FullyConnected(n_in, 2, rng)])


def region_ids(layers, grid):
    """Region index of every grid point (points with equal patterns share one)."""
    packed = np.packbits(activation_patterns(layers, grid), axis=1)
    _, ids = np.unique(packed, axis=0, return_inverse=True)
    return ids.ravel()


def verify_region(layers, grid, ids):
    """Compare the affine map of the largest region with the network on all its points."""
    region = np.bincount(ids).argmax()
    pts = grid[ids == region]
    A, c = region_affine_map(layers, pts[0])
    return A, c, len(pts), np.abs(forward(layers, pts) - (pts @ A + c)).max()


def main():
    X, y = make_moons(n_samples=1000, noise=0.2, random_state=S)
    perm = np.random.default_rng(S).permutation(len(y))
    tr, va = perm[200:], perm[:200]
    lo, hi = X.min(axis=0) - 0.5, X.max(axis=0) + 0.5
    gx, gy = np.meshgrid(np.linspace(lo[0], hi[0], 400), np.linspace(lo[1], hi[1], 400))
    grid = np.stack([gx.ravel(), gy.ravel()], axis=1)

    counts = {}
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    for ax, (name, widths) in zip(axes, NETS.items()):
        rng = np.random.default_rng(S)
        model = build(widths, rng)
        opt = Adam(model.params(), lr=1e-2)
        counts[name] = [region_ids(model.layers, grid).max() + 1]
        t0, val = time.time(), None
        for start, end in zip(CHECKPOINTS[:-1], CHECKPOINTS[1:]):
            hist = train(model, opt, X[tr], y[tr], end - start, 32, rng, X_val=X[va], y_val=y[va])
            val = hist["val_acc"][-1]
            ids = region_ids(model.layers, grid)
            counts[name].append(ids.max() + 1)
        append_experiment(f"B4 moons {name}", {"widths": widths, "lr": 1e-2, "batch": 32,
                          "epochs": EPOCHS, "optimizer": "adam", "seed": S}, val, None, time.time() - t0)
        A, c, n_pts, err = verify_region(model.layers, grid, ids)
        n = widths[0]
        bound = f"max {1 + n + n * (n - 1) // 2}" if len(widths) == 1 else ""
        print(f"{name:6s} val {val:.3f} regions {counts[name]} {bound}")
        print(f"       largest region: {n_pts} points, |net - affine| <= {err:.1e}")
        print(f"       A = {np.round(A, 3).tolist()}, c = {np.round(c, 3).tolist()}")
        assert err < 1e-9

        colours = np.random.default_rng(0).random((ids.max() + 1, 3)) * 0.6 + 0.4
        ax.imshow(colours[ids].reshape(400, 400, 3), origin="lower",
                  extent=[lo[0], hi[0], lo[1], hi[1]], aspect="auto")
        z = forward(model.layers, grid)
        ax.contour(gx, gy, (z[:, 1] - z[:, 0]).reshape(400, 400), levels=[0], colors="k")
        ax.scatter(*X[va].T, c=y[va], cmap="coolwarm", s=8, edgecolors="k", linewidths=0.3)
        ax.set_title(f"{name}: {counts[name][-1]} regions, val acc {val:.3f}")
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "b4_regions.png"), dpi=120)

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, c in counts.items():
        ax.plot(range(len(CHECKPOINTS)), c, marker="o", label=name)
    ax.set_xticks(range(len(CHECKPOINTS)), CHECKPOINTS)
    ax.set_yscale("log")
    ax.set_xlabel("epoch")
    ax.set_ylabel("regions on the 400 x 400 grid")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "b4_region_counts.png"), dpi=120)

    with open(os.path.join(OUT, "b4_region_counts.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["net"] + [f"epoch_{e}" for e in CHECKPOINTS])
        w.writerows([name] + list(c) for name, c in counts.items())


if __name__ == "__main__":
    main()
