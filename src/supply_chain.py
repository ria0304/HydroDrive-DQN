"""Genetic algorithm for hydrogen supply-chain: production, storage, transport."""

import csv

import numpy as np


N_PLANTS = 3
N_STORAGE = 3
N_ROUTES = 3

Q_PROD_MAX = 1.2    # upper bound of the production-capacity scale gene
Q_STORE_MAX = 2.5   # upper bound of the storage-capacity scale gene (robust design may need > nominal)

PLANT_CAP = np.array([10.0, 16.0, 8.0])
PLANT_CAPEX = np.array([1.1, 0.85, 1.35])
STORE_CAP = np.array([25.0, 40.0, 18.0])
STORE_COEF = np.array([0.22, 0.18, 0.30])


def configure_bounds(cfg):
    """Read gene upper bounds from the 'ga' config block."""
    global Q_PROD_MAX, Q_STORE_MAX
    Q_PROD_MAX = float(cfg.get("q_prod_max", Q_PROD_MAX))
    Q_STORE_MAX = float(cfg.get("q_store_max", Q_STORE_MAX))


def encode_random(rng):
    x = np.zeros(N_PLANTS + N_STORAGE + N_ROUTES + 2)
    x[:N_PLANTS] = rng.integers(0, 2, size=N_PLANTS)
    if np.sum(x[:N_PLANTS]) == 0:
        x[rng.integers(0, N_PLANTS)] = 1
    x[N_PLANTS:N_PLANTS + N_STORAGE] = rng.integers(0, 2, size=N_STORAGE)
    if np.sum(x[N_PLANTS:N_PLANTS + N_STORAGE]) == 0:
        x[N_PLANTS + rng.integers(0, N_STORAGE)] = 1
    x[N_PLANTS + N_STORAGE:N_PLANTS + N_STORAGE + N_ROUTES] = rng.random(N_ROUTES)
    x[-2] = rng.uniform(0.4, 1.0)
    x[-1] = rng.uniform(0.3, min(1.5, Q_STORE_MAX))
    return x


def repair(x):
    y = x.copy()
    y[:N_PLANTS] = (y[:N_PLANTS] >= 0.5).astype(float)
    if y[:N_PLANTS].sum() < 1:
        y[int(np.argmax(x[:N_PLANTS]))] = 1.0
    y[N_PLANTS:N_PLANTS + N_STORAGE] = (y[N_PLANTS:N_PLANTS + N_STORAGE] >= 0.5).astype(float)
    if y[N_PLANTS:N_PLANTS + N_STORAGE].sum() < 1:
        sl = N_PLANTS + int(np.argmax(x[N_PLANTS:N_PLANTS + N_STORAGE]))
        y[sl] = 1.0
    y[N_PLANTS + N_STORAGE:N_PLANTS + N_STORAGE + N_ROUTES] = np.clip(
        y[N_PLANTS + N_STORAGE:N_PLANTS + N_STORAGE + N_ROUTES], 0.0, 1.0
    )
    y[-2] = np.clip(y[-2], 0.2, Q_PROD_MAX)
    y[-1] = np.clip(y[-1], 0.2, Q_STORE_MAX)
    return y


def evaluate_chromosome(x, scenario, params):
    """
    Fitness = C_production + C_transport + C_storage + C_shortage
    subject to supply + external >= demand (penalized if violated).
    """
    x = repair(x)
    plants = x[:N_PLANTS]
    stores = x[N_PLANTS:N_PLANTS + N_STORAGE]
    routes = x[N_PLANTS + N_STORAGE:N_PLANTS + N_STORAGE + N_ROUTES]
    q_prod = x[-2]
    q_store = x[-1]

    h = params["hydrogen"]
    em = params["emissions"]
    re = float(scenario["renewable_generation"])
    demand = float(scenario["demand"])
    eta = h["eta_electrolyzer"]
    lhv = params["fuel_cell"]["lhv_h2_mj_per_kg"]

    plant_ok = np.asarray(scenario.get("plant_ok", np.ones(N_PLANTS)), dtype=float)   # supply disruption: plant outage
    ext_avail = h["external_avail_kg_h"] * float(scenario.get("external_scale", 1.0))  # supply disruption: external cut
    derate = float(scenario.get("storage_derate", 1.0))                                # storage availability derate

    plant_cap = PLANT_CAP * q_prod
    plant_capex = PLANT_CAPEX
    prod_potential = plants * plant_ok * plant_cap * np.clip(re / 100.0, 0.15, 1.4) * eta
    production = float(np.sum(prod_potential))

    store_scale = float(scenario.get("storage_scaling", 1.0))
    store_cap = STORE_CAP * q_store * stores * store_scale
    storage_total = float(np.sum(store_cap)) * derate
    storage_cost = float(np.sum(stores * STORE_COEF * store_cap))

    dist = np.array([h["transport_distance_km"], 70.0, 28.0])
    route_flow = routes / (np.sum(routes) + 1e-9) * production
    transport_cost = float(np.sum(route_flow * dist * 0.012))

    elec_needed = production * lhv / 3.6 / max(eta, 1e-6)
    c_prod = float(np.sum(plants * plant_capex) + 0.045 * elec_needed)

    available = production + 0.35 * storage_total + ext_avail
    shortage = max(0.0, demand - available)
    resilience_pen = float(scenario.get("resilience_penalty", 18.0))
    c_short = resilience_pen * shortage
    total = c_prod + transport_cost + storage_cost + c_short

    green_frac = float(np.clip(re / 130.0, 0.0, 1.0))
    h2_cost = c_prod + transport_cost + storage_cost
    shortage_mass = max(0.0, demand - min(available, demand))
    co2_emitted = (
        min(production, demand) * (green_frac * em["green_kgco2_per_kgh2"]
                                   + (1.0 - green_frac) * em["grey_kgco2_per_kgh2"])
        + shortage_mass * em["grey_kgco2_per_kgh2"]
    )
    sat = 0.0 if demand <= 1e-9 else min(1.0, available / demand)
    return total, {
        "production_cost": c_prod,
        "transport_cost": transport_cost,
        "storage_cost": storage_cost,
        "shortage": shortage,
        "total_cost": total,
        "h2_cost": h2_cost,
        "co2_kg": co2_emitted,
        "production": production,
        "available": available,
        "demand": demand,
        "demand_satisfaction": sat,
        "plants": plants.tolist(),
        "stores": stores.tolist(),
        "routes": routes.tolist(),
        "q_prod": q_prod,
        "q_store": q_store,
    }


class SupplyChainGA:
    def __init__(self, params, cfg, seed=0):
        self.params = params
        self.pop_size = int(cfg.get("pop_size", 36))
        self.n_gen = int(cfg.get("n_gen", 24))
        self.cx_prob = cfg.get("crossover_prob", 0.85)
        self.mut_prob = cfg.get("mutation_prob", 0.12)
        self.rng = np.random.default_rng(seed)
        self.n_var = N_PLANTS + N_STORAGE + N_ROUTES + 2
        self.shortage_penalty = float(cfg.get("shortage_penalty", 80.0))
        configure_bounds(cfg)

    def _crossover(self, a, b):
        if self.rng.random() > self.cx_prob:
            return a.copy(), b.copy()
        point = int(self.rng.integers(1, self.n_var))
        c1 = np.concatenate([a[:point], b[point:]])
        c2 = np.concatenate([b[:point], a[point:]])
        return repair(c1), repair(c2)

    def _mutate(self, x):
        y = x.copy()
        for i in range(self.n_var):
            if self.rng.random() < self.mut_prob:
                if i < N_PLANTS + N_STORAGE:
                    y[i] = 1.0 - (y[i] >= 0.5)
                else:
                    y[i] += self.rng.normal(0, 0.12 if i < self.n_var - 2 else 0.25)
        return repair(y)

    def optimize(self, scenario):
        pop = np.array([encode_random(self.rng) for _ in range(self.pop_size)])
        fit = np.array([evaluate_chromosome(x, scenario, self.params)[0] for x in pop])
        best_x = pop[int(np.argmin(fit))].copy()
        best_f = float(np.min(fit))
        for _ in range(self.n_gen):
            new = []
            elite = int(np.argmin(fit))
            new.append(pop[elite].copy())
            while len(new) < self.pop_size:
                i, j = self.rng.integers(0, self.pop_size, size=2)
                k, m = self.rng.integers(0, self.pop_size, size=2)
                p1 = pop[i] if fit[i] < fit[j] else pop[j]
                p2 = pop[k] if fit[k] < fit[m] else pop[m]
                c1, c2 = self._crossover(p1, p2)
                new.append(self._mutate(c1))
                if len(new) < self.pop_size:
                    new.append(self._mutate(c2))
            pop = np.array(new)
            fit = np.array([evaluate_chromosome(x, scenario, self.params)[0] for x in pop])
            idx = int(np.argmin(fit))
            if fit[idx] < best_f:
                best_f = float(fit[idx])
                best_x = pop[idx].copy()
        total, info = evaluate_chromosome(best_x, scenario, self.params)
        info["configuration"] = _config_label(best_x)
        return best_x, total, info

    # ------------------------------------------------------------------
    # Robust (scenario-based, chance-constrained) design
    # ------------------------------------------------------------------
    def _evolve(self, fitness):
        pop = np.array([encode_random(self.rng) for _ in range(self.pop_size)])
        fit = np.array([fitness(x) for x in pop])
        best_x, best_f = pop[int(np.argmin(fit))].copy(), float(np.min(fit))
        for _ in range(self.n_gen):
            new = [pop[int(np.argmin(fit))].copy()]
            while len(new) < self.pop_size:
                i, j = self.rng.integers(0, self.pop_size, size=2)
                k, m = self.rng.integers(0, self.pop_size, size=2)
                p1 = pop[i] if fit[i] < fit[j] else pop[j]
                p2 = pop[k] if fit[k] < fit[m] else pop[m]
                c1, c2 = self._crossover(p1, p2)
                new.append(self._mutate(c1))
                if len(new) < self.pop_size:
                    new.append(self._mutate(c2))
            pop = np.array(new)
            fit = np.array([fitness(x) for x in pop])
            idx = int(np.argmin(fit))
            if fit[idx] < best_f:
                best_f, best_x = float(fit[idx]), pop[idx].copy()
        return best_x, best_f

    def optimize_robust(self, scenarios, threshold=0.95, target=0.97, lam=500.0):
        """Minimize E[total cost] over sampled scenarios subject to the chance constraint
        P(demand_satisfaction >= threshold) >= target, enforced as a penalty:
            fitness = mean(total_cost) + lam * max(0, target - p_hat).
        Returns (best_x, info) where info reports the in-sample success probability."""
        S = scenarios_to_arrays(scenarios, self.shortage_penalty)

        def fitness(x):
            total, sat, _ = evaluate_batch(x, S, self.params)
            p_hat = float(np.mean(sat >= threshold))
            return float(np.mean(total)) + lam * max(0.0, target - p_hat)

        best_x, best_f = self._evolve(fitness)
        total, sat, h2c = evaluate_batch(best_x, S, self.params)
        info = {
            "configuration": _config_label(best_x),
            "train_p_success": float(np.mean(sat >= threshold)),
            "train_mean_total_cost": float(np.mean(total)),
            "train_mean_h2_cost": float(np.mean(h2c)),
            "target": float(target),
            "n_train_scenarios": int(len(scenarios)),
        }
        return best_x, info


def scenarios_to_arrays(rows, shortage_penalty=80.0):
    """Stack scenario dicts into arrays for vectorized evaluation."""
    return {
        "re": np.array([float(r["renewable_generation"]) for r in rows]),
        "demand": np.array([float(r["demand"]) for r in rows]),
        "plant_ok": np.array([r.get("plant_ok", [1.0] * N_PLANTS) for r in rows], dtype=float),
        "external_scale": np.array([float(r.get("external_scale", 1.0)) for r in rows]),
        "storage_derate": np.array([float(r.get("storage_derate", 1.0)) for r in rows]),
        "storage_scaling": np.array([float(r.get("storage_scaling", 1.0)) for r in rows]),
        "shortage_penalty": float(shortage_penalty),
    }


def evaluate_batch(x, S, params):
    """Vectorized evaluate_chromosome over scenario arrays S.
    Returns (total_cost[n], demand_satisfaction[n], h2_cost[n]); identical formulas to evaluate_chromosome."""
    x = repair(x)
    plants = x[:N_PLANTS]
    stores = x[N_PLANTS:N_PLANTS + N_STORAGE]
    routes = x[N_PLANTS + N_STORAGE:N_PLANTS + N_STORAGE + N_ROUTES]
    q_prod, q_store = x[-2], x[-1]
    h = params["hydrogen"]
    eta = h["eta_electrolyzer"]
    lhv = params["fuel_cell"]["lhv_h2_mj_per_kg"]
    re, demand = S["re"], S["demand"]

    pot = (plants * PLANT_CAP * q_prod)[None, :] * S["plant_ok"] * np.clip(re / 100.0, 0.15, 1.4)[:, None] * eta
    production = pot.sum(axis=1)
    cap_unit = STORE_CAP * q_store * stores
    scale = S["storage_scaling"]
    storage_total = cap_unit.sum() * scale * S["storage_derate"]
    storage_cost = float(np.sum(stores * STORE_COEF * cap_unit)) * scale

    dist = np.array([h["transport_distance_km"], 70.0, 28.0])
    flow = (routes / (np.sum(routes) + 1e-9))[None, :] * production[:, None]
    transport = (flow * dist[None, :] * 0.012).sum(axis=1)
    elec = production * lhv / 3.6 / max(eta, 1e-6)
    c_prod = float(np.sum(plants * PLANT_CAPEX)) + 0.045 * elec

    available = production + 0.35 * storage_total + h["external_avail_kg_h"] * S["external_scale"]
    shortage = np.maximum(0.0, demand - available)
    total = c_prod + transport + storage_cost + S["shortage_penalty"] * shortage
    h2c = c_prod + transport + storage_cost
    sat = np.where(demand <= 1e-9, 0.0, np.minimum(1.0, available / np.maximum(demand, 1e-9)))
    return total, sat, h2c


def _config_label(x):
    x = repair(x)
    plants = "".join("1" if v >= 0.5 else "0" for v in x[:N_PLANTS])
    stores = "".join("1" if v >= 0.5 else "0" for v in x[N_PLANTS:N_PLANTS + N_STORAGE])
    return f"P{plants}_S{stores}_Q{x[-2]:.2f}/{x[-1]:.2f}"


def save_supply_results(rows, path):
    if not rows:
        return
    keys = [
        "configuration",
        "production_cost",
        "transport_cost",
        "storage_cost",
        "shortage",
        "total_cost",
        "production",
        "available",
        "demand",
        "demand_satisfaction",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
