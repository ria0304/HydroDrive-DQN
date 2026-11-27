"""Adaptive DQN: replay buffer, target network, Double-DQN, Adam, domain randomization."""

import csv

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
        opt = cfg.get("optimizer", "adam")
        self.q = MLP(sizes, lr=cfg.get("lr", 8e-4), seed=seed, optimizer=opt)
        self.q_tgt = MLP(sizes, lr=cfg.get("lr", 8e-4), seed=seed + 1, optimizer=opt)
        self.q_tgt.copy_from(self.q)
        self.n_actions = n_actions
        self.gamma = cfg.get("gamma", 0.99)
        self.batch_size = int(cfg.get("batch_size", 64))
        self.target_update = int(cfg.get("target_update", 20))
        self.double = bool(cfg.get("double_dqn", True))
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
        q_next_tgt = self.q_tgt.predict(ns)
        if self.double:
            a_star = np.argmax(self.q.predict(ns), axis=1)
            max_next = q_next_tgt[np.arange(self.batch_size), a_star]
        else:
            max_next = np.max(q_next_tgt, axis=1)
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
        q = MLP.load(path, lr=cfg.get("lr", 8e-4), optimizer=cfg.get("optimizer", "adam"))
        agent.q = q
        agent.q_tgt.copy_from(q)
        agent.epsilon = cfg.get("epsilon_end", 0.05)
        return agent


def train_dqn(env, agent, weights, episodes, adaptive=True, log_path=None, stride=1,
              randomize_context=False, ctx_seed=0, epsilon_start=None):
    """Train for `episodes`. With randomize_context=True the renewable / demand /
    price / initial-storage profiles are re-drawn every episode (domain
    randomization) so the policy cannot overfit one synthetic trajectory."""
    rows = []
    ctx_rng = np.random.default_rng(ctx_seed + 12345)
    if epsilon_start is not None:
        agent.epsilon = float(epsilon_start)
    for ep in range(episodes):
        if randomize_context and hasattr(env, "randomize_context"):
            env.randomize_context(ctx_rng)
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
            "fc_starts": m["fc_starts"],
            "loss": last_loss,
            "cost": m["cost_usd"],
            "co2": m["co2_kg"],
            "energy_loss": m["energy_loss_kwh"],
            "risk": m["risk"],
            "epsilon": agent.epsilon,
        }
        rows.append(row)
        if (ep + 1) % 5 == 0 or ep == 0 or ep + 1 == episodes:
            print(
                f"[{agent.mode_name}] ep {ep+1:03d}/{episodes}  R={total_r:8.2f}  "
                f"H2={m['h2_kg']:.4f} kg  starts={m['fc_starts']:.0f}  SOC={env.soc:.3f}  eps={agent.epsilon:.3f}",
                flush=True,
            )
    if randomize_context and hasattr(env, "restore_context"):
        env.restore_context()
    if log_path:
        with open(log_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
    return rows


def convergence_summary(rows, window=20):
    """First-window vs last-window mean reward and relative improvement."""
    if not rows:
        return {}
    r = np.array([float(x["reward"]) for x in rows])
    w = max(1, min(window, len(r) // 2))
    first, last = float(np.mean(r[:w])), float(np.mean(r[-w:]))
    return {
        "episodes": len(r),
        "reward_first_window": first,
        "reward_last_window": last,
        "reward_last_window_std": float(np.std(r[-w:])),
        "improvement_abs": last - first,
    }


def rollout(env, policy_fn, weights, adaptive=True):
    s = env.reset()
    done = False
    total_r = 0.0
    while not done:
        a = policy_fn(s)
        s, r, done, _ = env.step(a, weights, adaptive=adaptive)
        total_r += r
    return total_r, env.metrics, env.trace, env.soc
