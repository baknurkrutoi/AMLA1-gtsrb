"""Convolution and pooling via im2col (NumPy only, no Python loops over pixels).

Tensor layout is (N, C, H, W). im2col turns a batch into a matrix with one row
per output position: shape (N*Ho*Wo, C*kh*kw). col2im is its adjoint (scatter-add),
used in the backward pass.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from amla.layers import Layer, Param


def _out_size(size, k, stride, pad):
    return (size + 2 * pad - k) // stride + 1


def im2col(x, kh, kw, stride=1, pad=0):
    """x (N,C,H,W) -> cols (N*Ho*Wo, C*kh*kw)."""
    n, c, _, _ = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (pad, pad), (pad, pad)))
    windows = sliding_window_view(xp, (kh, kw), axis=(2, 3))  # (N,C,Hp-kh+1,Wp-kw+1,kh,kw)
    windows = windows[:, :, ::stride, ::stride]  # (N,C,Ho,Wo,kh,kw)
    ho, wo = windows.shape[2], windows.shape[3]
    cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(n * ho * wo, c * kh * kw)
    return cols


def col2im(cols, x_shape, kh, kw, stride=1, pad=0):
    """Adjoint of im2col: scatter-add cols back to an array of shape x_shape."""
    n, c, h, w = x_shape
    ho = _out_size(h, kh, stride, pad)
    wo = _out_size(w, kw, stride, pad)
    hp, wp = h + 2 * pad, w + 2 * pad
    d6 = cols.reshape(n, ho, wo, c, kh, kw)
    oh = (np.arange(ho) * stride)[None, :, None, None, None, None]
    ow = (np.arange(wo) * stride)[None, None, :, None, None, None]
    ki = np.arange(kh)[None, None, None, None, :, None]
    kj = np.arange(kw)[None, None, None, None, None, :]
    rows = oh + ki  # (1,Ho,1,1,kh,1)
    colsidx = ow + kj  # (1,1,Wo,1,1,kw)
    ni = np.arange(n)[:, None, None, None, None, None]
    ci = np.arange(c)[None, None, None, :, None, None]
    dxp = np.zeros((n, c, hp, wp))
    np.add.at(dxp, (ni, ci, rows, colsidx), d6)
    if pad:
        return dxp[:, :, pad:-pad, pad:-pad]
    return dxp


class Conv2d(Layer):
    """Convolution with padding and stride. Weights (F, C, kh, kw), He init."""

    def __init__(self, c_in, c_out, kernel, rng, stride=1, pad=0):
        self.kh = self.kw = kernel
        self.stride = stride
        self.pad = pad
        fan_in = c_in * kernel * kernel
        self.W = Param(rng.standard_normal((c_out, c_in, kernel, kernel)) * np.sqrt(2.0 / fan_in), "W")
        self.b = Param(np.zeros(c_out), "b")
        self._cols = None
        self._x_shape = None

    def params(self):
        return [self.W, self.b]

    def forward(self, x):
        n, _, h, w = x.shape
        f = self.W.value.shape[0]
        ho = _out_size(h, self.kh, self.stride, self.pad)
        wo = _out_size(w, self.kw, self.stride, self.pad)
        cols = im2col(x, self.kh, self.kw, self.stride, self.pad)
        self._cols = cols
        self._x_shape = x.shape
        wmat = self.W.value.reshape(f, -1)  # (F, C*kh*kw)
        out = cols @ wmat.T + self.b.value  # (N*Ho*Wo, F)
        return out.reshape(n, ho, wo, f).transpose(0, 3, 1, 2)

    def backward(self, dout):
        f = self.W.value.shape[0]
        dout2 = dout.transpose(0, 2, 3, 1).reshape(-1, f)  # (N*Ho*Wo, F)
        self.W.grad += (dout2.T @ self._cols).reshape(self.W.value.shape)
        self.b.grad += dout2.sum(axis=0)
        wmat = self.W.value.reshape(f, -1)
        dcols = dout2 @ wmat  # (N*Ho*Wo, C*kh*kw)
        return col2im(dcols, self._x_shape, self.kh, self.kw, self.stride, self.pad)


class MaxPool2d(Layer):
    def __init__(self, kernel, stride=None):
        self.k = kernel
        self.stride = stride or kernel
        self._argmax = None
        self._x_shape = None

    def forward(self, x):
        n, c, h, w = x.shape
        ho = _out_size(h, self.k, self.stride, 0)
        wo = _out_size(w, self.k, self.stride, 0)
        # Treat each channel as a 1-channel image so windows stay within one channel.
        cols = im2col(x.reshape(n * c, 1, h, w), self.k, self.k, self.stride, 0)
        self._argmax = cols.argmax(axis=1)
        self._x_shape = x.shape
        return cols.max(axis=1).reshape(n, c, ho, wo)

    def backward(self, dout):
        n, c, h, w = self._x_shape
        dflat = dout.reshape(-1)
        dcols = np.zeros((dflat.size, self.k * self.k))
        dcols[np.arange(dflat.size), self._argmax] = dflat
        dx = col2im(dcols, (n * c, 1, h, w), self.k, self.k, self.stride, 0)
        return dx.reshape(n, c, h, w)


class BatchNorm2d(Layer):
    """Per-channel batch norm for (N, C, H, W): reuses BatchNorm1d on (N*H*W, C)."""

    def __init__(self, c, momentum=0.1, eps=1e-5):
        from amla.layers import BatchNorm1d

        self.bn = BatchNorm1d(c, momentum=momentum, eps=eps)

    def params(self):
        return self.bn.params()

    def train(self):
        self.bn.train()

    def eval(self):
        self.bn.eval()

    def forward(self, x):
        n, c, h, w = x.shape
        y = self.bn.forward(x.transpose(0, 2, 3, 1).reshape(-1, c))
        return y.reshape(n, h, w, c).transpose(0, 3, 1, 2)

    def backward(self, dout):
        n, c, h, w = dout.shape
        dx = self.bn.backward(dout.transpose(0, 2, 3, 1).reshape(-1, c))
        return dx.reshape(n, h, w, c).transpose(0, 3, 1, 2)


class Flatten(Layer):
    def __init__(self):
        self._shape = None

    def forward(self, x):
        self._shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self._shape)
