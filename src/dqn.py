"""Adaptive DQN with experience replay and target network."""

import csv
from collections import deque

import numpy as np

from .nn import MLP


class ReplayBuffer:
    def __init__(self, capacity, state_dim, seed=0):
        self.capacity = int(capacity)
        self.state_dim = int(state_dim)
        self.ptr = 0
        self.size = 0
        self.s = np.zeros((self.capacity, state_dim), dtype=np.float64)
        self.a = np.zeros(self.capacity, dtype=np.int32)
        self.r = np.zeros(self.capacity, dtype=np.float64)
        self.ns = np.zeros((self.capacity, state_dim), dtype=np.float64)
        self.d = np.zeros(self.capacity, dtype=np.float64)
        self.rng = np.random.default_rng(seed)

    def add(self, s, a, r, ns, done):
        i = self.ptr
        self.s[i] = s
        self.a[i] = a
        self.r[i] = r
        self.ns[i] = ns
        self.d[i] = 1.0 if done else 0.0
        self.ptr = (self.ptr + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size):
        idx = self.rng.integers(0, self.size, size=batch_size)
        return self.s[idx], self.a[idx], self.r[idx], self.ns[idx], self.d[idx]


class DQNAgent:
    def __init__(self, state_dim, n_actions, cfg, seed=0):
        hidden = cfg.get("hidden", [128, 128])
        sizes = [state_dim] + list(hidden) + [n_actions]
        self.q = MLP(sizes, lr=cfg.get("lr", 8e-4), seed=seed)
        self.q_tgt = MLP(sizes, lr=cfg.get("lr", 8e-4), seed=seed + 1)
        self.q_tgt.copy_from(self.q)
        self.n_actions = n_actions
        self.gamma = cfg.get("gamma", 0.99)
        self.batch_size = int(cfg.get("batch_size", 64))
        self.target_update = int(cfg.get("target_update", 20))
        self.eps_start = cfg.get("epsilon_start", 1.0)
        self.eps_end = cfg.get("epsilon_end", 0.05)
        self.eps_decay = cfg.get("epsilon_decay", 0.985)
        self.epsilon = self.eps_start
        self.buffer = ReplayBuffer(cfg.get("buffer_size", 20000), state_dim, seed=seed + 7)
        self.rng = np.random.default_rng(seed + 3)
        self.learn_steps = 0
        self.mode_name = "dqn"

    def act(self, state, greedy=False):
        if (not greedy) and self.rng.random() < self.epsilon:
            return int(self.rng.integers(0, self.n_actions))
        q = self.q.predict(state.reshape(1, -1))[0]
        return int(np.argmax(q))

    def decay_epsilon(self):
        self.epsilon = max(self.eps_end, self.epsilon * self.eps_decay)

    def learn(self):
        if self.buffer.size < self.batch_size:
            return 0.0
        s, a, r, ns, d = self.buffer.sample(self.batch_size)
        q_next = self.q_tgt.predict(ns)
        max_next = np.max(q_next, axis=1)
        y_full = self.q.predict(s)
        target = y_full.copy()
        y = r + self.gamma * max_next * (1.0 - d)
        target[np.arange(self.batch_size), a] = y
        loss = self.q.train_batch(s, target)
        self.learn_steps += 1
        if self.learn_steps % self.target_update == 0:
            self.q_tgt.copy_from(self.q)
        return loss

    def save(self, path):
        self.q.save(path)

    @classmethod
    def load(cls, path, state_dim, n_actions, cfg, seed=0):
        agent = cls(state_dim, n_actions, cfg, seed=seed)
        q = MLP.load(path, lr=cfg.get("lr", 8e-4))
        agent.q = q
        agent.q_tgt.copy_from(q)
        agent.epsilon = cfg.get("epsilon_end", 0.05)
        return agent


def train_dqn(env, agent, weights, episodes, adaptive=True, log_path=None, stride=1):
    rows = []
    for ep in range(episodes):
        s = env.reset()
        total_r = 0.0
        last_loss = 0.0
        steps = 0
        k = 0
        done = False
        while not done:
            if k % stride == 0:
                a = agent.act(s)
            ns, r, done, _ = env.step(a, weights, adaptive=adaptive)
            agent.buffer.add(s, a, r, ns, done)
            if k % stride == 0:
                last_loss = agent.learn()
            s = ns
            total_r += r
            steps += 1
            k += 1
        agent.decay_epsilon()
        m = env.metrics
        row = {
            "episode": ep + 1,
            "reward": total_r,
            "hydrogen": m["h2_kg"],
            "SOC_error": abs(env.soc - env.p["battery"]["soc_ref"]),
            "degradation": m["degradation"],
            "loss": last_loss,
            "cost": m["cost_usd"],
            "co2": m["co2_kg"],
            "energy_loss": m["energy_loss_kwh"],
            "risk": m["risk"],
            "epsilon": agent.epsilon,
        }
        rows.append(row)
        print(
            f"[{agent.mode_name}] ep {ep+1:03d}/{episodes}  R={total_r:8.2f}  "
            f"H2={m['h2_kg']:.4f} kg  SOC={env.soc:.3f}  eps={agent.epsilon:.3f}",
            flush=True,
        )
    if log_path:
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows


def rollout(env, policy_fn, weights, adaptive=True):
    s = env.reset()
    done = False
    total_r = 0.0
    while not done:
        a = policy_fn(s)
        s, r, done, _ = env.step(a, weights, adaptive=adaptive)
        total_r += r
    return total_r, env.metrics, env.trace, env.soc
