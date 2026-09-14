"""Minimal NumPy MLP used as the DQN Q-network."""

import numpy as np


def _relu(x):
    return np.maximum(x, 0.0)


def _relu_grad(x):
    return (x > 0.0).astype(np.float64)


class MLP:
    def __init__(self, sizes, lr=8e-4, seed=0):
        rng = np.random.default_rng(seed)
        self.sizes = list(sizes)
        self.lr = lr
        self.w = []
        self.b = []
        for n_in, n_out in zip(sizes[:-1], sizes[1:]):
            scale = np.sqrt(2.0 / n_in)
            self.w.append(rng.normal(0.0, scale, size=(n_in, n_out)))
            self.b.append(np.zeros(n_out))

    def forward(self, x, cache=False):
        a = x
        zs = []
        acts = [a]
        for i, (w, b) in enumerate(zip(self.w, self.b)):
            z = a @ w + b
            zs.append(z)
            if i < len(self.w) - 1:
                a = _relu(z)
            else:
                a = z
            acts.append(a)
        if cache:
            return a, zs, acts
        return a

    def predict(self, x):
        return self.forward(x)

    def train_batch(self, x, y):
        pred, zs, acts = self.forward(x, cache=True)
        n = x.shape[0]
        delta = (2.0 / n) * (pred - y)
        dw = [None] * len(self.w)
        db = [None] * len(self.b)
        for i in reversed(range(len(self.w))):
            dw[i] = acts[i].T @ delta
            db[i] = np.sum(delta, axis=0)
            if i > 0:
                delta = (delta @ self.w[i].T) * _relu_grad(zs[i - 1])
        for i in range(len(self.w)):
            self.w[i] -= self.lr * np.clip(dw[i], -5.0, 5.0)
            self.b[i] -= self.lr * np.clip(db[i], -5.0, 5.0)
        return float(np.mean((pred - y) ** 2))

    def copy_from(self, other):
        self.w = [w.copy() for w in other.w]
        self.b = [b.copy() for b in other.b]
        self.sizes = list(other.sizes)
        self.lr = other.lr

    def clone(self):
        other = MLP(self.sizes, lr=self.lr, seed=0)
        other.copy_from(self)
        return other

    def save(self, path):
        np.savez(path, sizes=np.array(self.sizes), **{f"w{i}": w for i, w in enumerate(self.w)},
                 **{f"b{i}": b for i, b in enumerate(self.b)})

    @classmethod
    def load(cls, path, lr=8e-4):
        data = np.load(path, allow_pickle=True)
        sizes = data["sizes"].tolist()
        net = cls(sizes, lr=lr, seed=0)
        net.w = [data[f"w{i}"] for i in range(len(sizes) - 1)]
        net.b = [data[f"b{i}"] for i in range(len(sizes) - 1)]
        return net
