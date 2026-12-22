import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amla.layers import FullyConnected  # noqa: E402
from amla.losses import l2_penalty, softmax_with_cross_entropy  # noqa: E402
from tests.gradcheck import numerical_grad, rel_error  # noqa: E402


def test_cross_entropy_gradient():
    rng = np.random.default_rng(0)
    z = rng.standard_normal((9, 43))
    y = rng.integers(0, 43, 9)
    _, dz = softmax_with_cross_entropy(z, y)
    num = numerical_grad(lambda: softmax_with_cross_entropy(z, y)[0], z)
    assert rel_error(dz, num) < 1e-5


def test_cross_entropy_stable_for_large_logits():
    z = np.array([[1000.0, 0.0, -1000.0]])
    loss, dz = softmax_with_cross_entropy(z, np.array([0]))
    assert np.isfinite(loss) and np.all(np.isfinite(dz))
    assert loss < 1e-6


def test_l2_gradient():
    rng = np.random.default_rng(1)
    layer = FullyConnected(4, 3, rng)
    layer.W.value = rng.standard_normal((4, 3))
    layer.zero_grad()
    l2_penalty(layer.params(), 0.1)
    analytic = layer.W.grad.copy()  # copy: later penalty calls add to W.grad
    num = numerical_grad(lambda: l2_penalty(layer.params(), 0.1), layer.W.value)
    assert rel_error(analytic, num) < 1e-5
    assert np.all(layer.b.grad == 0)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
