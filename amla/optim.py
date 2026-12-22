"""Optimisers and learning-rate schedules (NumPy only)."""
import numpy as np


class SGD:
    """SGD with momentum: v = mu*v - lr*g, w = w + v."""

    def __init__(self, params, lr=0.01, momentum=0.9):
        self.params = list(params)
        self.lr = lr
        self.momentum = momentum
        self.velocity = [np.zeros_like(p.value) for p in self.params]

    def step(self):
        for p, v in zip(self.params, self.velocity):
            v *= self.momentum
            v -= self.lr * p.grad
            p.value += v

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()


class Adam:
    """Adam with bias correction."""

    def __init__(self, params, lr=1e-3, beta1=0.9, beta2=0.999, eps=1e-8):
        self.params = list(params)
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.m = [np.zeros_like(p.value) for p in self.params]
        self.v = [np.zeros_like(p.value) for p in self.params]

    def step(self):
        self.t += 1
        b1t = 1 - self.beta1 ** self.t
        b2t = 1 - self.beta2 ** self.t
        for p, m, v in zip(self.params, self.m, self.v):
            m *= self.beta1
            m += (1 - self.beta1) * p.grad
            v *= self.beta2
            v += (1 - self.beta2) * p.grad ** 2
            m_hat = m / b1t
            v_hat = v / b2t
            p.value -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def zero_grad(self):
        for p in self.params:
            p.zero_grad()


class StepLR:
    """Multiply the learning rate by gamma every `step_size` epochs."""

    def __init__(self, optimizer, step_size, gamma=0.5):
        self.opt = optimizer
        self.base_lr = optimizer.lr
        self.step_size = step_size
        self.gamma = gamma

    def on_epoch_end(self, epoch):
        """epoch counts from 1; the rate is updated after each completed epoch."""
        self.opt.lr = self.base_lr * self.gamma ** (epoch // self.step_size)


class CosineLR:
    """Cosine decay from the base rate to min_lr over total_epochs."""

    def __init__(self, optimizer, total_epochs, min_lr=0.0):
        self.opt = optimizer
        self.base_lr = optimizer.lr
        self.total = total_epochs
        self.min_lr = min_lr

    def on_epoch_end(self, epoch):
        frac = min(epoch, self.total) / self.total
        self.opt.lr = self.min_lr + 0.5 * (self.base_lr - self.min_lr) * (1 + np.cos(np.pi * frac))
