import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amla.conv import Conv2d, Flatten, MaxPool2d  # noqa: E402
from tests.gradcheck import numerical_grad, rel_error  # noqa: E402

TOL = 1e-5


def _check(layer, x, rng):
    w = rng.standard_normal(layer.forward(x).shape)

    def loss():
        return float(np.sum(layer.forward(x) * w))

    layer.zero_grad()
    layer.forward(x)
    dx = layer.backward(w.copy())
    errs = {"x": rel_error(dx, numerical_grad(loss, x))}
    for p in layer.params():
        analytic = p.grad.copy()
        errs[p.name] = rel_error(analytic, numerical_grad(loss, p.value))
    return errs


def test_conv_gradients_pad_stride():
    rng = np.random.default_rng(0)
    layer = Conv2d(3, 4, 3, rng, stride=2, pad=1)
    errs = _check(layer, rng.standard_normal((2, 3, 7, 6)), rng)
    assert max(errs.values()) < TOL, errs


def test_conv_gradients_plain():
    rng = np.random.default_rng(1)
    layer = Conv2d(2, 3, 3, rng)
    errs = _check(layer, rng.standard_normal((2, 2, 6, 6)), rng)
    assert max(errs.values()) < TOL, errs


def test_maxpool_gradient():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((2, 3, 6, 6))  # distinct values, so argmax is stable
    errs = _check(MaxPool2d(2), x, rng)
    assert errs["x"] < TOL, errs


def test_conv_matches_torch():
    try:
        import torch
        import torch.nn.functional as F
    except ImportError:
        print("torch not installed, skipping")
        return
    rng = np.random.default_rng(3)
    layer = Conv2d(3, 5, 3, rng, stride=2, pad=1)
    x = rng.standard_normal((4, 3, 9, 8))
    w = rng.standard_normal((4, 5, 5, 4))
    out = layer.forward(x)
    dx = layer.backward(w)

    xt = torch.tensor(x, dtype=torch.float64, requires_grad=True)
    wt = torch.tensor(layer.W.value, dtype=torch.float64, requires_grad=True)
    bt = torch.tensor(layer.b.value, dtype=torch.float64, requires_grad=True)
    yt = F.conv2d(xt, wt, bt, stride=2, padding=1)
    yt.backward(torch.tensor(w))
    assert np.max(np.abs(out - yt.detach().numpy())) < 1e-6
    assert np.max(np.abs(dx - xt.grad.numpy())) < 1e-6
    assert np.max(np.abs(layer.W.grad - wt.grad.numpy())) < 1e-6
    assert np.max(np.abs(layer.b.grad - bt.grad.numpy())) < 1e-6


def test_batchnorm2d_gradients():
    from amla.conv import BatchNorm2d

    rng = np.random.default_rng(4)
    layer = BatchNorm2d(3)
    layer.bn.gamma.value = rng.standard_normal(3)
    layer.bn.beta.value = rng.standard_normal(3)
    errs = _check(layer, rng.standard_normal((4, 3, 6, 6)), rng)
    assert max(errs.values()) < 1e-5, errs


def test_augment_shapes_and_identity():
    from amla.augment import augment, random_shift

    rng = np.random.default_rng(5)
    x = rng.standard_normal((4, 3, 8, 8))
    assert augment(x, rng).shape == x.shape
    assert np.allclose(random_shift(x, 0, rng), x)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
