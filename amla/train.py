"""Training loop, evaluation and experiment logging for the NumPy library."""
import csv
import datetime
import json
import os
import time

import numpy as np

from amla.losses import l2_penalty, softmax_with_cross_entropy


def preprocess(X):
    """uint8 (N,32,32,3) -> float (N, 3072), scaled to [0, 1]."""
    return X.reshape(X.shape[0], -1).astype(np.float64) / 255.0


def batches(n, batch_size, rng, shuffle=True):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for start in range(0, n, batch_size):
        yield idx[start:start + batch_size]


def recalibrate_bn(model, X, batch_size=2048):
    """Set BatchNorm running statistics to the exact averages over X.

    Running statistics are an exponential moving average over training steps, so
    they lag behind the weights. Here every BatchNorm1d layer gets the cumulative
    mean of its batch statistics over X (Dropout switched off during this pass).
    """
    from amla.layers import BatchNorm1d, Dropout

    bns = [l for l in model.layers if isinstance(l, BatchNorm1d)]
    drops = [l for l in model.layers if isinstance(l, Dropout)]
    old_momentum = [b.momentum for b in bns]
    old_drop = [d.training for d in drops]
    for d in drops:
        d.training = False
    model.train()
    k = 0
    for start in range(0, X.shape[0], batch_size):
        k += 1
        for b in bns:
            b.momentum = 1.0 / k  # running = running*(1-1/k) + batch/k -> cumulative mean
        model.forward(X[start:start + batch_size])
    for b, m in zip(bns, old_momentum):
        b.momentum = m
    for d, t in zip(drops, old_drop):
        d.training = t


def predict(model, X, batch_size=1024):
    model.eval()
    out = []
    for start in range(0, X.shape[0], batch_size):
        out.append(model.forward(X[start:start + batch_size]))
    model.train()
    return np.concatenate(out).argmax(axis=1)


def accuracy(model, X, y):
    return float(np.mean(predict(model, X) == y))


def train(model, opt, X, y, epochs, batch_size, rng, weight_decay=0.0,
          scheduler=None, X_val=None, y_val=None, log=None, bn_recal=True,
          augment=None):
    """Train and return a history dict with per-epoch loss and accuracies.

    If bn_recal is True, BatchNorm statistics are recalibrated on the training
    set before each evaluation, so eval-mode accuracy is not distorted by lag.
    """
    hist = {"epoch": [], "loss": [], "train_acc": [], "val_acc": [], "time": []}
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        total_loss, correct = 0.0, 0
        for idx in batches(X.shape[0], batch_size, rng):
            xb, yb = X[idx], y[idx]
            if augment is not None:
                xb = augment(xb, rng)
            model.zero_grad()
            logits = model.forward(xb)
            loss, dlogits = softmax_with_cross_entropy(logits, yb)
            if weight_decay:
                loss += l2_penalty(model.params(), weight_decay)
            model.backward(dlogits)
            opt.step()
            total_loss += loss * len(idx)
            correct += int(np.sum(logits.argmax(axis=1) == yb))
        if scheduler is not None:
            scheduler.on_epoch_end(epoch)
        train_acc = correct / X.shape[0]
        val_acc = float("nan")
        if X_val is not None:
            if bn_recal:
                recalibrate_bn(model, X)
            val_acc = accuracy(model, X_val, y_val)
        dt = time.time() - t0
        hist["epoch"].append(epoch)
        hist["loss"].append(total_loss / X.shape[0])
        hist["train_acc"].append(train_acc)
        hist["val_acc"].append(val_acc)
        hist["time"].append(dt)
        if log:
            log(f"epoch {epoch:3d} loss {hist['loss'][-1]:.4f} train {train_acc:.4f} val {val_acc:.4f} lr {opt.lr:.2e} {dt:.1f}s")
    return hist


LOG_PATH = os.path.join("experiments", "experiment_log.csv")
LOG_FIELDS = ["date", "run", "config", "val_acc", "test_acc", "train_time_s"]


def append_experiment(run, config, val_acc, test_acc, train_time_s, path=LOG_PATH):
    """Append one row to the experiment CSV (created with a header if missing)."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=LOG_FIELDS)
        if new:
            w.writeheader()
        w.writerow({
            "date": datetime.datetime.now().isoformat(timespec="seconds"),
            "run": run,
            "config": json.dumps(config, sort_keys=True),
            "val_acc": "" if val_acc is None else f"{val_acc:.4f}",
            "test_acc": "" if test_acc is None else f"{test_acc:.4f}",
            "train_time_s": f"{train_time_s:.1f}",
        })
