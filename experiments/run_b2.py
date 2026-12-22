"""B2.3: CNN of our own design, trained with the NumPy library and NumPy augmentation.

Usage: python experiments/run_b2.py [epochs]
"""
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amla.augment import augment  # noqa: E402
from amla.config import variant  # noqa: E402
from amla.conv import BatchNorm2d, Conv2d, Flatten, MaxPool2d  # noqa: E402
from amla.data import load_gtsrb, track_split  # noqa: E402
from amla.layers import BatchNorm1d, Dropout, FullyConnected, ReLU, Sequential  # noqa: E402
from amla.optim import Adam, CosineLR  # noqa: E402
from amla.train import accuracy, append_experiment, train  # noqa: E402

V = variant()
S = V["s"]
OUT = "experiments"


def build_cnn(rng):
    return Sequential([
        Conv2d(3, 24, 3, rng, pad=1), BatchNorm2d(24), ReLU(), MaxPool2d(2),      # 16x16
        Conv2d(24, 48, 3, rng, pad=1), BatchNorm2d(48), ReLU(), MaxPool2d(2),     # 8x8
        Conv2d(48, 96, 3, rng, pad=1), BatchNorm2d(96), ReLU(), MaxPool2d(2),   # 4x4
        Flatten(),
        FullyConnected(96 * 4 * 4, 256, rng), BatchNorm1d(256), ReLU(),
        Dropout(0.3, rng),
        FullyConnected(256, 43, rng),
    ])


def to_nchw(X):
    return X.transpose(0, 3, 1, 2).astype(np.float64) / 255.0


def load_data():
    X, y, track = load_gtsrb("data", "train")
    Xt, yt, _ = load_gtsrb("data", "test")
    tr, va = track_split(y, track, 0.2, seed=S)
    Xtr = to_nchw(X[tr])
    mean = Xtr.mean(axis=(0, 2, 3), keepdims=True)  # per-channel, train only
    prep = lambda A: A - mean  # noqa: E731
    return prep(Xtr), y[tr], prep(to_nchw(X[va])), y[va], prep(to_nchw(Xt)), yt


def main(epochs):
    rng = np.random.default_rng(S)
    Xtr, ytr, Xva, yva, Xte, yte = load_data()
    model = build_cnn(rng)
    lr, batch = 1e-3, 128
    opt = Adam(model.params(), lr=lr)
    sched = CosineLR(opt, total_epochs=epochs, min_lr=1e-5)
    cfg = {"arch": "conv24-conv48-conv96-fc256-fc43 + BN", "lr": lr, "schedule": "cosine",
           "epochs": epochs, "batch": batch, "augment": "shift2+brightness/contrast",
           "optimizer": "adam", "dropout": 0.3, "seed": S, "split": "track"}
    t0 = time.time()
    hist = train(model, opt, Xtr, ytr, epochs, batch, rng, scheduler=sched,
                 X_val=Xva, y_val=yva, log=print, augment=augment,
                 bn_recal=False)  # EMA statistics suffice here; recal would add a full pass per epoch
    train_time = time.time() - t0
    val_acc = accuracy(model, Xva, yva)
    test_acc = accuracy(model, Xte, yte)  # touched once, for the final result
    print(f"final val {val_acc:.4f} test {test_acc:.4f}  time {train_time:.0f}s")
    append_experiment("B2.3 cnn", cfg, val_acc, test_acc, train_time)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist["epoch"], hist["loss"]); ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss")
    ax[1].plot(hist["epoch"], hist["train_acc"], label="train acc")
    ax[1].plot(hist["epoch"], hist["val_acc"], label="val acc")
    ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "b2_cnn_curves.png"), dpi=120)
    return test_acc


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 15)
