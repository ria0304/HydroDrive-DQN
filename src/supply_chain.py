"""Genetic algorithm for hydrogen supply-chain: production, storage, transport."""

import csv

import numpy as np


N_PLANTS = 3
N_STORAGE = 3
N_ROUTES = 3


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
    x[-1] = rng.uniform(0.3, 1.0)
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
    y[-2] = np.clip(y[-2], 0.2, 1.2)
    y[-1] = np.clip(y[-1], 0.2, 1.2)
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

    plant_cap = np.array([10.0, 16.0, 8.0]) * q_prod
    plant_capex = np.array([1.1, 0.85, 1.35])
    prod_potential = plants * plant_cap * np.clip(re / 100.0, 0.15, 1.4) * eta
    production = float(np.sum(prod_potential))

    store_scale = float(scenario.get("storage_scaling", 1.0))
    store_cap = np.array([25.0, 40.0, 18.0]) * q_store * stores * store_scale
    storage_total = float(np.sum(store_cap))
    storage_cost = float(np.sum(stores * np.array([0.22, 0.18, 0.30]) * store_cap))

    dist = np.array([h["transport_distance_km"], 70.0, 28.0])
    route_flow = routes / (np.sum(routes) + 1e-9) * production
    transport_cost = float(np.sum(route_flow * dist * 0.012))

    elec_needed = production * lhv / 3.6 / max(eta, 1e-6)
    c_prod = float(np.sum(plants * plant_capex) + 0.045 * elec_needed)

    available = production + 0.35 * storage_total + h["external_avail_kg_h"]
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
                    y[i] += self.rng.normal(0, 0.12)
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
