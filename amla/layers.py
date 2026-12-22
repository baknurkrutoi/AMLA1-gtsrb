"""Layers with explicit forward and backward passes (NumPy only).

Every layer exposes:
  forward(x) -> y          (caches what backward needs)
  backward(dout) -> dx     (accumulates parameter gradients in Param.grad)
  params() -> list of Param
  train() / eval()         (switches Dropout and BatchNorm1d behaviour)
"""
import numpy as np


class Param:
    """A parameter tensor with its accumulated gradient."""

    def __init__(self, value, name=""):
        self.value = np.asarray(value, dtype=np.float64)
        self.grad = np.zeros_like(self.value)
        self.name = name

    def zero_grad(self):
        self.grad[...] = 0.0


class Layer:
    training = True

    def params(self):
        return []

    def train(self):
        self.training = True

    def eval(self):
        self.training = False

    def zero_grad(self):
        for p in self.params():
            p.zero_grad()


class FullyConnected(Layer):
    """y = x W + b with He initialisation."""

    def __init__(self, n_in, n_out, rng):
        self.W = Param(rng.standard_normal((n_in, n_out)) * np.sqrt(2.0 / n_in), "W")
        self.b = Param(np.zeros(n_out), "b")
        self._x = None

    def params(self):
        return [self.W, self.b]

    def forward(self, x):
        self._x = x
        return x @ self.W.value + self.b.value

    def backward(self, dout):
        self.W.grad += self._x.T @ dout
        self.b.grad += dout.sum(axis=0)
        return dout @ self.W.value.T


class ReLU(Layer):
    def __init__(self):
        self._mask = None

    def forward(self, x):
        self._mask = x > 0
        return x * self._mask

    def backward(self, dout):
        return dout * self._mask


class Dropout(Layer):
    """Inverted dropout: kept units are scaled by 1/(1-p) during training.

    fixed_mask can be set (e.g. in gradient checks) to reuse one mask.
    """

    def __init__(self, p, rng):
        self.p = p
        self.rng = rng
        self.fixed_mask = None
        self._mask = None

    def forward(self, x):
        if not self.training or self.p == 0.0:
            self._mask = None
            return x
        if self.fixed_mask is not None:
            self._mask = self.fixed_mask
        else:
            keep = self.rng.random(x.shape) >= self.p
            self._mask = keep / (1.0 - self.p)
        return x * self._mask

    def backward(self, dout):
        if self._mask is None:
            return dout
        return dout * self._mask


class BatchNorm1d(Layer):
    """Batch normalisation over the batch axis.

    Training: batch mean/variance, running statistics are updated.
    Evaluation: running statistics.
    """

    def __init__(self, n, momentum=0.1, eps=1e-5):
        self.gamma = Param(np.ones(n), "gamma")
        self.beta = Param(np.zeros(n), "beta")
        self.momentum = momentum
        self.eps = eps
        self.running_mean = np.zeros(n)
        self.running_var = np.ones(n)
        self._cache = None

    def params(self):
        return [self.gamma, self.beta]

    def forward(self, x):
        if self.training:
            mu = x.mean(axis=0)
            var = x.var(axis=0)  # biased variance, as in the assignment formula
            inv_std = 1.0 / np.sqrt(var + self.eps)
            xhat = (x - mu) * inv_std
            m = self.momentum
            self.running_mean = (1 - m) * self.running_mean + m * mu
            self.running_var = (1 - m) * self.running_var + m * var
            self._cache = ("train", xhat, inv_std, x.shape[0])
        else:
            inv_std = 1.0 / np.sqrt(self.running_var + self.eps)
            xhat = (x - self.running_mean) * inv_std
            self._cache = ("eval", xhat, inv_std, x.shape[0])
        return self.gamma.value * xhat + self.beta.value

    def backward(self, dout):
        mode, xhat, inv_std, n = self._cache
        self.gamma.grad += (dout * xhat).sum(axis=0)
        self.beta.grad += dout.sum(axis=0)
        dxhat = dout * self.gamma.value
        if mode == "eval":
            return dxhat * inv_std
        # Full gradient through batch mean and variance:
        # dx = inv_std / N * (N dxhat - sum(dxhat) - xhat * sum(dxhat * xhat))
        return (inv_std / n) * (
            n * dxhat - dxhat.sum(axis=0) - xhat * (dxhat * xhat).sum(axis=0)
        )


class Sequential(Layer):
    def __init__(self, layers):
        self.layers = list(layers)

    def params(self):
        return [p for layer in self.layers for p in layer.params()]

    def train(self):
        for layer in self.layers:
            layer.train()

    def eval(self):
        for layer in self.layers:
            layer.eval()

    def forward(self, x):
        for layer in self.layers:
            x = layer.forward(x)
        return x

    def backward(self, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout
