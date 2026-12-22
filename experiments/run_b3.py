"""B3.2: PyTorch CNNs for GTSRB, trained from scratch.

Model selection uses only the track-split validation set:
    python experiments/run_b3.py train --name wide --width 48 --aug strong --epochs 12
Final model (all training tracks, settings chosen on validation), then one test run:
    python experiments/run_b3.py train --name final --full ...
    python experiments/run_b3.py test --name final

Training is resumable: a checkpoint is written to runs/ after every epoch, and
repeating the same command continues from it.
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amla.config import variant  # noqa: E402
from amla.data import NUM_CLASSES, load_gtsrb, track_split  # noqa: E402
from amla.train import append_experiment  # noqa: E402

S = variant()["s"]
RUNS = "runs"


# ---------------------------------------------------------------- model
def conv_block(c_in, c_out, k=3):
    return nn.Sequential(nn.Conv2d(c_in, c_out, k, padding=k // 2, bias=False),
                         nn.BatchNorm2d(c_out), nn.ReLU(inplace=True))


class STN(nn.Module):
    """Spatial transformer: predicts an affine crop, starts as the identity."""

    def __init__(self):
        super().__init__()
        self.loc = nn.Sequential(
            nn.MaxPool2d(2), conv_block(3, 24, 5), nn.MaxPool2d(2), conv_block(24, 48),
            nn.MaxPool2d(2), nn.Flatten(), nn.Linear(48 * 16, 64), nn.ReLU(inplace=True))
        self.theta = nn.Linear(64, 6)
        nn.init.zeros_(self.theta.weight)
        with torch.no_grad():
            self.theta.bias.copy_(torch.tensor([1.0, 0, 0, 0, 1.0, 0]))

    def forward(self, x):
        theta = self.theta(self.loc(x)).view(-1, 2, 3)
        grid = F.affine_grid(theta, x.shape, align_corners=False)
        return F.grid_sample(x, grid, align_corners=False, padding_mode="border")


class SignNet(nn.Module):
    """Three double-conv stages; the classifier sees stages 2 and 3."""

    def __init__(self, w=32, dropout=0.4, stn=False):
        super().__init__()
        self.stn = STN() if stn else nn.Identity()
        self.s1 = nn.Sequential(conv_block(3, w), conv_block(w, w), nn.MaxPool2d(2))
        self.s2 = nn.Sequential(conv_block(w, 2 * w), conv_block(2 * w, 2 * w), nn.MaxPool2d(2))
        self.s3 = nn.Sequential(conv_block(2 * w, 4 * w), conv_block(4 * w, 4 * w), nn.MaxPool2d(2))
        self.head = nn.Sequential(
            nn.Dropout(dropout), nn.Linear((2 * w + 4 * w) * 16, 256, bias=False),
            nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(dropout),
            nn.Linear(256, NUM_CLASSES))

    def forward(self, x):
        x = self.stn(x).contiguous(memory_format=torch.channels_last)
        a = self.s2(self.s1(x))
        b = self.s3(a)
        return self.head(torch.cat([F.max_pool2d(a, 2).flatten(1), b.flatten(1)], 1))


# ---------------------------------------------------------------- data
def prepare(X, norm):
    x = torch.from_numpy(X).permute(0, 3, 1, 2).float() / 255.0
    return normalise(x, norm)


def normalise(x, norm):
    if norm == "image":  # removes most of the lighting differences between photos
        m = x.mean(dim=(1, 2, 3), keepdim=True)
        s = x.std(dim=(1, 2, 3), keepdim=True)
        return (x - m) / (s + 0.02)
    return (x - 0.33) / 0.27


def augment(x, mode, g):
    """Batch augmentation. No flips: they turn some signs into other classes."""
    if mode == "none":
        return x
    n = x.shape[0]
    u = lambda lo, hi: torch.rand(n, generator=g) * (hi - lo) + lo  # noqa: E731
    k = 1.0 if mode == "strong" else 0.5
    ang = u(-0.26 * k, 0.26 * k)  # up to 15 degrees
    sx, sy = u(1 - 0.18 * k, 1 + 0.18 * k), u(1 - 0.18 * k, 1 + 0.18 * k)
    sh = u(-0.2 * k, 0.2 * k)
    cos, sin = torch.cos(ang), torch.sin(ang)
    theta = torch.stack([
        torch.stack([sx * cos, sx * (sh * cos - sin), u(-0.16 * k, 0.16 * k)], 1),
        torch.stack([sy * sin, sy * (sh * sin + cos), u(-0.16 * k, 0.16 * k)], 1)], 1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    x = F.grid_sample(x, grid, align_corners=False, padding_mode="border")
    # lighting: contrast and brightness
    x = x * u(1 - 0.4 * k, 1 + 0.4 * k)[:, None, None, None] + u(-0.3 * k, 0.3 * k)[:, None, None, None]
    if mode == "strong":
        blur = torch.rand(n, generator=g) < 0.25  # low resolution / motion blur
        if blur.any():
            x[blur] = F.interpolate(F.avg_pool2d(x[blur], 2), scale_factor=2, mode="bilinear",
                                    align_corners=False)
        # occlusion: one random rectangle in 30% of the images
        cy, cx = torch.randint(0, 32, (n,), generator=g), torch.randint(0, 32, (n,), generator=g)
        h, w = torch.randint(3, 8, (n,), generator=g), torch.randint(3, 8, (n,), generator=g)
        r = torch.arange(32)
        box = (((r[None] - cy[:, None]).abs() < h[:, None])[:, :, None]
               & ((r[None] - cx[:, None]).abs() < w[:, None])[:, None, :])
        box &= (torch.rand(n, generator=g) < 0.3)[:, None, None]
        x = x.masked_fill(box[:, None], 0.0)
    return x


# ---------------------------------------------------------------- training
@torch.no_grad()
def predict(model, x, bs=512):
    model.eval()
    return torch.cat([model(x[i:i + bs]) for i in range(0, len(x), bs)])


def train(a):
    torch.manual_seed(S)
    g = torch.Generator().manual_seed(S)
    X, y, track = load_gtsrb("data", "train")
    tr, va = track_split(y, track, 0.2, seed=S)
    if a.full:
        tr = np.arange(len(y))
    xtr, ytr = prepare(X[tr], a.norm), torch.from_numpy(y[tr])
    xva, yva = prepare(X[va], a.norm), torch.from_numpy(y[va])

    counts = torch.bincount(ytr, minlength=NUM_CLASSES).float()
    loss_w = (len(ytr) / (NUM_CLASSES * counts)) if a.balance == "weighted" else None

    model = SignNet(a.width, a.dropout, a.stn).to(memory_format=torch.channels_last)
    ema = copy.deepcopy(model)
    opt = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, nesterov=True, weight_decay=5e-4)
    steps = len(ytr) // a.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps * a.epochs, pct_start=0.2)

    cfg = {k: v for k, v in vars(a).items() if k != "cmd"}
    cfg["seed"] = S
    path = os.path.join(RUNS, f"b3_{a.name}.pt")
    start, elapsed = 0, 0.0
    if os.path.exists(path):
        c = torch.load(path, weights_only=False)
        if c["cfg"] != cfg:
            sys.exit(f"{path} belongs to a run with other settings; choose another --name")
        if c["epoch"] == a.epochs:
            sys.exit("this run is already finished")
        for obj, key in [(model, "model"), (ema, "ema"), (opt, "opt"), (sched, "sched")]:
            obj.load_state_dict(c[key])
        g.set_state(c["rng"])
        torch.set_rng_state(c["torch_rng"])
        start, elapsed = c["epoch"], c["time"]

    val = None
    for epoch in range(start + 1, a.epochs + 1):
        t0 = time.time()
        model.train()
        if a.balance == "oversample":
            order = torch.multinomial(1.0 / counts[ytr], len(ytr), replacement=True, generator=g)
        else:
            order = torch.randperm(len(ytr), generator=g)
        tot = 0.0
        for i in range(steps):
            idx = order[i * a.batch:(i + 1) * a.batch]
            xb = augment(xtr[idx], a.aug, g)
            loss = F.cross_entropy(model(xb), ytr[idx], weight=loss_w, label_smoothing=a.smooth)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            tot += loss.item()
            with torch.no_grad():  # averaged weights, used for evaluation
                done = (epoch - 1) * steps + i + 1
                d = min(0.998, (1 + done) / (10 + done))
                for e, m in zip(ema.state_dict().values(), model.state_dict().values()):
                    if e.is_floating_point():
                        e.lerp_(m, 1 - d)
                    else:
                        e.copy_(m)
        msg = ""
        if not a.full:  # with --full the validation tracks are part of the training data
            val = (predict(ema, xva).argmax(1) == yva).float().mean().item()
            msg = f"val {val:.4f} "
        dt = time.time() - t0
        elapsed += dt
        print(f"{a.name} epoch {epoch:2d}/{a.epochs} loss {tot / steps:.4f} {msg}{dt:.0f}s", flush=True)
        torch.save({"cfg": cfg, "epoch": epoch, "time": elapsed, "model": model.state_dict(),
                    "ema": ema.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "rng": g.get_state(), "torch_rng": torch.get_rng_state(), "val": val}, path + ".tmp")
        os.replace(path + ".tmp", path)
    append_experiment(f"B3.2 {a.name}", cfg, val, None, elapsed)


def test(a):
    c = torch.load(os.path.join(RUNS, f"b3_{a.name}.pt"), weights_only=False)
    cfg = c["cfg"]
    model = SignNet(cfg["width"], cfg["dropout"], cfg["stn"]).to(memory_format=torch.channels_last)
    model.load_state_dict(c["ema"])
    X, y, _ = load_gtsrb("data", "test")
    logits = predict(model, prepare(X, cfg["norm"])).numpy()
    acc = float((logits.argmax(1) == y).mean())
    np.savez(os.path.join(RUNS, f"b3_{a.name}_test.npz"), logits=logits, y=y)
    print(json.dumps({"name": a.name, "epoch": c["epoch"], "test_acc": acc,
                      "errors": int((logits.argmax(1) != y).sum())}))
    append_experiment(f"B3.2 {a.name} (test)", cfg, c["val"], acc, c["time"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["train", "test"])
    p.add_argument("--name", required=True)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--dropout", type=float, default=0.4)
    p.add_argument("--stn", action="store_true")
    p.add_argument("--norm", choices=["global", "image"], default="global")
    p.add_argument("--aug", choices=["none", "light", "strong"], default="none")
    p.add_argument("--smooth", type=float, default=0.0)
    p.add_argument("--balance", choices=["none", "weighted", "oversample"], default="none")
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--full", action="store_true")
    args = p.parse_args()
    os.makedirs(RUNS, exist_ok=True)
    (train if args.cmd == "train" else test)(args)
