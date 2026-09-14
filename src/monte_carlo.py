"""Monte Carlo uncertainty: renewable + demand scenarios, 95% demand-satisfaction."""

import csv

import numpy as np

from .supply_chain import SupplyChainGA, evaluate_chromosome


def generate_scenarios(n, params, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        solar = max(0.0, rng.normal(70.0, 28.0))
        wind = max(0.0, rng.normal(40.0, 18.0))
        re = solar + wind
        demand = max(0.5, rng.lognormal(mean=np.log(7.5), sigma=0.35))
        rows.append(
            {
                "scenario": i + 1,
                "renewable_generation": re,
                "solar": solar,
                "wind": wind,
                "demand": demand,
            }
        )
    return rows


def run_monte_carlo(params, ga_cfg, n_scenarios, threshold=0.95, seed=0, ga=None, fixed_x=None, re_scaling=1.0, storage_scaling=1.0):
    scenarios = generate_scenarios(n_scenarios, params, seed=seed)
    if ga is None:
        ga = SupplyChainGA(params, ga_cfg, seed=seed + 11)
    results = []
    n_success = 0
    for sc in scenarios:
        sc = dict(sc)
        sc["renewable_generation"] = sc["renewable_generation"] * re_scaling
        sc["storage_scaling"] = storage_scaling
        if fixed_x is None:
            _, _, info = ga.optimize(sc)
        else:
            _, info = evaluate_chromosome(fixed_x, sc, params)
            info["configuration"] = "fixed"
        sat = info["demand_satisfaction"]
        success = 1 if sat >= threshold else 0
        n_success += success
        results.append(
            {
                "scenario": sc["scenario"],
                "renewable_generation": sc["renewable_generation"],
                "hydrogen_production": info["production"],
                "demand": sc["demand"],
                "demand_satisfaction": sat,
                "success": success,
                "total_cost": info["total_cost"],
                "h2_cost": info.get("h2_cost", info["total_cost"]),
                "co2_kg": info.get("co2_kg", 0.0),
                "shortage": info["shortage"],
            }
        )
    p_success = n_success / max(n_scenarios, 1)
    return results, p_success


def save_mc(results, path):
    keys = [
        "scenario",
        "renewable_generation",
        "hydrogen_production",
        "demand",
        "demand_satisfaction",
        "success",
        "total_cost",
        "h2_cost",
        "co2_kg",
        "shortage",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in results:
            w.writerow({k: r[k] for k in keys})
