import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from amla.layers import Param  # noqa: E402
from amla.optim import Adam, CosineLR, SGD, StepLR  # noqa: E402


def _quadratic(opt_cls, **kw):
    """Minimise 0.5*||w - target||^2; return the final distance."""
    target = np.array([1.0, -2.0, 3.0])
    p = Param(np.zeros(3))
    opt = opt_cls([p], **kw)
    for _ in range(2000):
        p.grad = p.value - target
        opt.step()
    return np.linalg.norm(p.value - target)


def test_sgd_momentum_converges():
    assert _quadratic(SGD, lr=0.05, momentum=0.9) < 1e-6


def test_adam_converges():
    assert _quadratic(Adam, lr=0.05) < 1e-3


def test_sgd_first_step_matches_formula():
    p = Param(np.array([1.0]))
    p.grad = np.array([2.0])
    opt = SGD([p], lr=0.5, momentum=0.9)
    opt.step()
    assert np.isclose(p.value[0], 1.0 - 0.5 * 2.0)


def test_adam_first_step_is_lr_times_sign():
    # With bias correction the first Adam step is lr * g / |g| (up to eps).
    p = Param(np.array([0.0]))
    p.grad = np.array([3.0])
    opt = Adam([p], lr=0.1)
    opt.step()
    assert np.isclose(p.value[0], -0.1, atol=1e-6)


def test_schedules():
    p = Param(np.zeros(1))
    opt = SGD([p], lr=1.0)
    sched = StepLR(opt, step_size=2, gamma=0.5)
    sched.on_epoch_end(1)
    assert opt.lr == 1.0
    sched.on_epoch_end(2)
    assert opt.lr == 0.5
    cos = CosineLR(opt, total_epochs=10, min_lr=0.0)
    cos.on_epoch_end(10)
    assert np.isclose(opt.lr, 0.0, atol=1e-12)


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
