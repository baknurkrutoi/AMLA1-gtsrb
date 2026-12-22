import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amla.layers import BatchNorm1d, Dropout, FullyConnected, ReLU, Sequential  # noqa: E402
from tests.gradcheck import numerical_grad, rel_error  # noqa: E402

TOL = 1e-5


def _check_layer(layer, x, rng):
    """Check dx and all parameter gradients against finite differences."""
    w = rng.standard_normal(layer.forward(x).shape)

    def loss():
        return float(np.sum(layer.forward(x) * w))

    layer.zero_grad()
    layer.forward(x)
    dx = layer.backward(w.copy())
    errs = {"x": rel_error(dx, numerical_grad(loss, x))}
    for p in layer.params():
        errs[p.name] = rel_error(p.grad.copy(), numerical_grad(loss, p.value))
    return errs


def test_fully_connected():
    rng = np.random.default_rng(0)
    errs = _check_layer(FullyConnected(5, 4, rng), rng.standard_normal((6, 5)), rng)
    assert max(errs.values()) < TOL, errs


def test_relu():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((6, 5))
    x[np.abs(x) < 1e-3] = 0.5  # keep away from the kink
    errs = _check_layer(ReLU(), x, rng)
    assert max(errs.values()) < TOL, errs


def test_dropout_fixed_mask():
    rng = np.random.default_rng(2)
    layer = Dropout(0.3, rng)
    layer.fixed_mask = (rng.random((6, 5)) >= 0.3) / 0.7
    errs = _check_layer(layer, rng.standard_normal((6, 5)), rng)
    assert max(errs.values()) < TOL, errs


def test_batchnorm_train():
    rng = np.random.default_rng(3)
    layer = BatchNorm1d(5)
    layer.gamma.value = rng.standard_normal(5)
    layer.beta.value = rng.standard_normal(5)
    errs = _check_layer(layer, rng.standard_normal((8, 5)), rng)
    assert max(errs.values()) < TOL, errs


def test_batchnorm_eval():
    rng = np.random.default_rng(4)
    layer = BatchNorm1d(5)
    layer.running_mean = rng.standard_normal(5)
    layer.running_var = rng.random(5) + 0.5
    layer.eval()
    errs = _check_layer(layer, rng.standard_normal((8, 5)), rng)
    assert max(errs.values()) < TOL, errs


def test_full_stack():
    rng = np.random.default_rng(5)
    net = Sequential([FullyConnected(4, 6, rng), BatchNorm1d(6), ReLU(), FullyConnected(6, 3, rng)])
    errs = _check_layer(net, rng.standard_normal((7, 4)), rng)
    assert max(errs.values()) < TOL, errs


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
