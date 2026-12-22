"""GTSRB loading, resizing to 32x32 RGB, and track-based splitting."""
import os

import numpy as np

IMG_SIZE = 32
NUM_CLASSES = 43


def _track_id(path):
    # GTSRB training files are named like 00012_00005.ppm: the prefix is the track.
    name = os.path.basename(path)
    return int(name.split("_")[0])


def load_gtsrb(root="data", split="train", cache=True):
    """Return (X uint8 [N,32,32,3], y int64 [N], track int64 [N]).

    Track ids are only available for the training split (torchvision stores
    the file paths). For the test split the track array is filled with -1.
    """
    cache_path = os.path.join(root, f"gtsrb_{split}_{IMG_SIZE}.npz")
    if cache and os.path.exists(cache_path):
        z = np.load(cache_path)
        return z["X"], z["y"], z["track"]

    import torchvision

    ds = torchvision.datasets.GTSRB(root=root, split=split, download=True)
    n = len(ds)
    X = np.empty((n, IMG_SIZE, IMG_SIZE, 3), dtype=np.uint8)
    y = np.empty(n, dtype=np.int64)
    track = np.full(n, -1, dtype=np.int64)
    for i in range(n):
        img, label = ds[i]
        X[i] = np.asarray(img.convert("RGB").resize((IMG_SIZE, IMG_SIZE)), dtype=np.uint8)
        y[i] = label
        if split == "train":
            track[i] = _track_id(ds._samples[i][0])

    if cache:
        os.makedirs(root, exist_ok=True)
        np.savez_compressed(cache_path, X=X, y=y, track=track)
    return X, y, track


def track_key(y, track):
    """Unique group key per physical sign: (class, track) pairs."""
    return y.astype(np.int64) * 100000 + track.astype(np.int64)


def track_split(y, track, val_fraction=0.2, seed=0):
    """Split indices so that no (class, track) group appears on both sides.

    Groups are shuffled with numpy.random.default_rng(seed) and assigned to the
    validation side until about val_fraction of the images are there.
    """
    rng = np.random.default_rng(seed)
    keys = track_key(y, track)
    groups, inverse, counts = np.unique(keys, return_inverse=True, return_counts=True)
    order = rng.permutation(len(groups))
    target = val_fraction * len(y)
    val_groups = np.zeros(len(groups), dtype=bool)
    total = 0
    for g in order:
        if total >= target:
            break
        val_groups[g] = True
        total += counts[g]
    is_val = val_groups[inverse]
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def random_split(n, val_fraction=0.2, seed=0):
    """Plain random split of indices, used only to show the optimistic gap."""
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    n_val = int(round(val_fraction * n))
    return np.sort(perm[n_val:]), np.sort(perm[:n_val])
