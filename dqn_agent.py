"""
dqn_agent.py

The "student": a DQN agent with experience replay and a target network,
built on top of the from-scratch numpy MLP in neural_net.py.
"""

from collections import deque
import numpy as np
from neural_net import MLP


class ReplayBuffer:
    def __init__(self, capacity, rng):
        self.buffer = deque(maxlen=capacity)
        self.rng = rng

    def push(self, s, a, r, s2, done):
        self.buffer.append((s, a, r, s2, done))

    def sample(self, batch_size):
        idx = self.rng.integers(0, len(self.buffer), size=min(batch_size, len(self.buffer)))
        batch = [self.buffer[i] for i in idx]
        s, a, r, s2, done = zip(*batch)
        return (np.array(s, dtype=np.float32), np.array(a), np.array(r, dtype=np.float32),
                np.array(s2, dtype=np.float32), np.array(done, dtype=np.float32))

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(self, state_dim, n_actions, hidden_dim=64, lr=1e-3,
                 gamma=0.95, buffer_size=20000, batch_size=64,
                 eps_start=1.0, eps_end=0.05, eps_decay_steps=15000,
                 target_update_every=250, seed=0):
        self.q_net = MLP(state_dim, hidden_dim, n_actions, lr=lr, seed=seed)
        self.target_net = self.q_net.clone()
        self.n_actions = n_actions
        self.gamma = gamma
        self.batch_size = batch_size
        self.eps_start, self.eps_end, self.eps_decay_steps = eps_start, eps_end, eps_decay_steps
        self.target_update_every = target_update_every

        self.rng = np.random.default_rng(seed)
        self.buffer = ReplayBuffer(buffer_size, self.rng)
        self.total_steps = 0

    def epsilon(self):
        frac = min(1.0, self.total_steps / self.eps_decay_steps)
        return self.eps_start + frac * (self.eps_end - self.eps_start)

    def act(self, state, greedy=False):
        if (not greedy) and self.rng.random() < self.epsilon():
            return int(self.rng.integers(0, self.n_actions))
        q = self.q_net.predict(state[None, :])[0]
        return int(np.argmax(q))

    def store(self, s, a, r, s2, done):
        self.buffer.push(s, a, r, s2, done)

    def train_step(self):
        self.total_steps += 1
        if len(self.buffer) < self.batch_size:
            return None

        s, a, r, s2, done = self.buffer.sample(self.batch_size)

        q_next, _ = self.target_net.forward(s2)
        target = r + self.gamma * (1 - done) * np.max(q_next, axis=1)

        q_pred, cache = self.q_net.forward(s)
        grad_out = np.zeros_like(q_pred)
        # MSE loss gradient only on the taken action
        td_error = q_pred[np.arange(len(a)), a] - target
        grad_out[np.arange(len(a)), a] = 2.0 * td_error / len(a)
        self.q_net.backward_and_update(cache, grad_out)

        if self.total_steps % self.target_update_every == 0:
            self.target_net.load_from(self.q_net)

        return float(np.mean(td_error ** 2))