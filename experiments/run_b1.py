"""B1.4 (overfit 32 images) and B1.5 (FC-BN-ReLU-Dropout-FC-BN-ReLU-FC).

Usage: python experiments/run_b1.py overfit|main
"""
import os
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amla.config import variant  # noqa: E402
from amla.data import load_gtsrb, track_split  # noqa: E402
from amla.layers import BatchNorm1d, Dropout, FullyConnected, ReLU, Sequential  # noqa: E402
from amla.optim import Adam, CosineLR  # noqa: E402
from amla.train import accuracy, append_experiment, preprocess, train  # noqa: E402

V = variant()
S, H = V["s"], V["H"]
OUT = os.path.join("experiments")


def build_model(rng, dropout_p):
    return Sequential([
        FullyConnected(3072, H, rng), BatchNorm1d(H), ReLU(), Dropout(dropout_p, rng),
        FullyConnected(H, H, rng), BatchNorm1d(H), ReLU(),
        FullyConnected(H, 43, rng),
    ])


def load_data():
    X, y, track = load_gtsrb("data", "train")
    Xt, yt, _ = load_gtsrb("data", "test")
    tr, va = track_split(y, track, 0.2, seed=S)
    mean = preprocess(X[tr]).mean(axis=0)  # train-only statistics
    prep = lambda A: preprocess(A) - mean  # noqa: E731
    return prep(X[tr]), y[tr], prep(X[va]), y[va], prep(Xt), yt


def overfit():
    rng = np.random.default_rng(S)
    X, y, _ = load_gtsrb("data", "train")
    idx = rng.choice(len(y), 32, replace=False)
    Xs = preprocess(X[idx]) - preprocess(X[idx]).mean(axis=0)
    ys = y[idx]
    lr, batch = float(os.environ.get("OF_LR", 1e-2)), int(os.environ.get("OF_BS", 32))
    model = build_model(rng, dropout_p=0.0)  # dropout off for this test
    opt = Adam(model.params(), lr=lr)
    # X_val = the same 32 images: "val_acc" here is eval-mode accuracy on the training set.
    hist = train(model, opt, Xs, ys, epochs=20, batch_size=batch, rng=rng,
                 X_val=Xs, y_val=ys, log=print)
    reached = next((e for e, a in zip(hist["epoch"], hist["val_acc"]) if a == 1.0), None)
    print("first epoch with 100% train accuracy (eval mode):", reached)
    append_experiment("B1.4 overfit 32", {"n": 32, "lr": lr, "dropout": 0.0, "epochs": 20,
                                          "batch": batch, "H": H, "seed": S},
                      hist["val_acc"][-1], None, sum(hist["time"]))
    return hist


def main(epochs=40):
    rng = np.random.default_rng(S)
    Xtr, ytr, Xva, yva, Xte, yte = load_data()
    model = build_model(rng, dropout_p=0.3)
    opt = Adam(model.params(), lr=1e-3)
    sched = CosineLR(opt, total_epochs=epochs, min_lr=1e-5)
    cfg = {"H": H, "lr": 1e-3, "schedule": "cosine", "epochs": epochs, "batch": 128,
           "dropout": 0.3, "optimizer": "adam", "seed": S, "split": "track"}
    t0 = time.time()
    hist = train(model, opt, Xtr, ytr, epochs, 128, rng, scheduler=sched,
                 X_val=Xva, y_val=yva, log=print)
    train_time = time.time() - t0
    val_acc = accuracy(model, Xva, yva)
    test_acc = accuracy(model, Xte, yte)  # touched once, for the final result
    print(f"final val {val_acc:.4f} test {test_acc:.4f}")
    append_experiment("B1.5 main", cfg, val_acc, test_acc, train_time)

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(hist["epoch"], hist["loss"], label="train loss")
    ax[0].set_xlabel("epoch"); ax[0].set_ylabel("loss"); ax[0].legend()
    ax[1].plot(hist["epoch"], hist["train_acc"], label="train acc")
    ax[1].plot(hist["epoch"], hist["val_acc"], label="val acc")
    ax[1].set_xlabel("epoch"); ax[1].set_ylabel("accuracy"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, "b1_main_curves.png"), dpi=120)
    return test_acc


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "overfit"
    if mode == "overfit":
        overfit()
    else:
        main()
