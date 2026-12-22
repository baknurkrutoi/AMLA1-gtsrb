"""B1.3: gradient check of the full B1 architecture, and its exactly-zero gradients.

The bias of a fully connected layer followed by BatchNorm gets zero gradient:
BatchNorm subtracts the batch mean, so adding a constant b to every row of the
batch leaves the output unchanged. BatchNorm's own beta takes over its role.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amla.layers import BatchNorm1d, Dropout, FullyConnected, ReLU, Sequential  # noqa: E402
from amla.losses import l2_penalty, softmax_with_cross_entropy  # noqa: E402
from tests.gradcheck import numerical_grad  # noqa: E402

LAM = 1e-2


def _setup():
    rng = np.random.default_rng(2917)
    n, d, h, k = 12, 10, 8, 5
    drop = Dropout(0.3, rng)
    drop.fixed_mask = (rng.random((n, h)) >= 0.3) / 0.7
    net = Sequential([
        FullyConnected(d, h, rng), BatchNorm1d(h), ReLU(), drop,
        FullyConnected(h, h, rng), BatchNorm1d(h), ReLU(), FullyConnected(h, k, rng),
    ])
    names = ["fc1.W", "fc1.b", "bn1.gamma", "bn1.beta", "fc2.W", "fc2.b",
             "bn2.gamma", "bn2.beta", "fc3.W", "fc3.b"]
    return net, names, rng.standard_normal((n, d)), rng.integers(0, k, n)


def test_full_model_gradients():
    net, names, x, y = _setup()

    def loss():
        value, _ = softmax_with_cross_entropy(net.forward(x), y)
        return value + sum(0.5 * LAM * np.sum(p.value ** 2)
                           for p in net.params() if p.value.ndim == 2)

    net.zero_grad()
    _, dz = softmax_with_cross_entropy(net.forward(x), y)
    net.backward(dz)
    l2_penalty(net.params(), LAM)

    zero = []
    for name, p in zip(names, net.params()):
        num = numerical_grad(loss, p.value, eps=1e-5)
        scale = np.abs(p.grad) + np.abs(num)
        big = scale > 1e-6  # relative error is meaningless for gradients near zero
        assert np.max(np.abs(p.grad - num)) < 1e-7, name
        if np.max(np.abs(p.grad)) < 1e-14:
            zero.append(name)
        else:
            err = np.max(np.abs(p.grad - num)[big] / scale[big])
            print(f"  {name:10s} rel. error {err:.1e}")
            assert err < 1e-5, (name, err)
    print("  zero gradient:", zero)
    assert zero == ["fc1.b", "fc2.b"]


if __name__ == "__main__":
    test_full_model_gradients()
    print("ok test_full_model_gradients")
