"""
neural_net.py

A minimal 2-layer MLP implemented from scratch with numpy (forward pass,
backward pass, and Adam updates) — no autodiff framework required.
Used as the Q-function approximator for the DQN student agent.
"""

import numpy as np


class MLP:
    def __init__(self, in_dim, hidden_dim, out_dim, lr=1e-3, seed=0):
        rng = np.random.default_rng(seed)
        # He initialization
        self.W1 = rng.normal(0, np.sqrt(2.0 / in_dim), size=(in_dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)
        self.W2 = rng.normal(0, np.sqrt(2.0 / hidden_dim), size=(hidden_dim, out_dim)).astype(np.float32)
        self.b2 = np.zeros(out_dim, dtype=np.float32)

        self.lr = lr
        # Adam state
        self._m = {k: np.zeros_like(v) for k, v in self.params().items()}
        self._v = {k: np.zeros_like(v) for k, v in self.params().items()}
        self._t = 0
        self.beta1, self.beta2, self.eps = 0.9, 0.999, 1e-8

    def params(self):
        return {"W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}

    def forward(self, X):
        """X: (batch, in_dim) -> returns Q values (batch, out_dim) and cache for backward."""
        z1 = X @ self.W1 + self.b1
        a1 = np.maximum(z1, 0.0)  # ReLU
        z2 = a1 @ self.W2 + self.b2
        cache = (X, z1, a1)
        return z2, cache

    def predict(self, X):
        q, _ = self.forward(X)
        return q

    def backward_and_update(self, cache, grad_out):
        """grad_out: dL/d(output), shape (batch, out_dim)."""
        X, z1, a1 = cache
        batch = X.shape[0]

        dW2 = a1.T @ grad_out / batch
        db2 = grad_out.mean(axis=0)

        da1 = grad_out @ self.W2.T
        dz1 = da1 * (z1 > 0)
        dW1 = X.T @ dz1 / batch
        db1 = dz1.mean(axis=0)

        grads = {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}
        self._adam_step(grads)

    def _adam_step(self, grads):
        self._t += 1
        for k, g in grads.items():
            self._m[k] = self.beta1 * self._m[k] + (1 - self.beta1) * g
            self._v[k] = self.beta2 * self._v[k] + (1 - self.beta2) * (g ** 2)
            m_hat = self._m[k] / (1 - self.beta1 ** self._t)
            v_hat = self._v[k] / (1 - self.beta2 ** self._t)
            update = self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
            setattr(self, k, getattr(self, k) - update)

    def clone(self):
        """Return a target-network copy with identical weights."""
        clone = MLP.__new__(MLP)
        clone.W1, clone.b1 = self.W1.copy(), self.b1.copy()
        clone.W2, clone.b2 = self.W2.copy(), self.b2.copy()
        clone.lr = self.lr
        return clone

    def load_from(self, other):
        self.W1, self.b1 = other.W1.copy(), other.b1.copy()
        self.W2, self.b2 = other.W2.copy(), other.b2.copy()