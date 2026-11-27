"""Monte Carlo validation of the hydrogen supply chain.

SUCCESS CRITERION
    A scenario is a success iff  demand_satisfaction = min(1, available_H2 / demand) >= success_threshold
    (default 0.95).  P(success) is the fraction of scenarios that succeed; it is reported with a 95% Wilson
    confidence interval.  The framework target is P(success) >= success_probability_target (default 0.95).

SCENARIO MODEL  (every scenario draws all of the following; parameters in data/vehicle_params.json)
    Renewable generation   solar ~ N(mu_s, sd_s)+, wind ~ N(mu_w, sd_w)+  (truncated at 0).
                           Renewable-shortage ("drought") event with prob p_drought: both scaled by U(lo, hi).
    Demand fluctuation     demand ~ LogNormal(ln(median), sigma);
                           demand-surge event with prob p_surge: demand scaled by U(lo, hi).
    Supply disruptions     each plant independently offline with prob p_outage;
                           external hydrogen supply cut (to 0) with prob p_cut;
                           storage availability derated by U(lo, hi) with prob p_derate.
    Real data              if data_source.mode == "csv", solar / wind / demand are bootstrapped from
                           data/real/scenarios.csv instead of the parametric draws (disruptions still overlaid).

DESIGN vs VALIDATION
    The supply chain is DESIGNED on one scenario set (design_train_seed) with a chance-constrained GA and
    VALIDATED on an independent set (validation_seed), so the reported P(success) is out-of-sample.
"""

import csv

import numpy as np

from .real_data import load_scenario_pool
from .supply_chain import SupplyChainGA, evaluate_chromosome

_DEFAULT_MODEL = {
    "solar_mean_kw": 70.0, "solar_std_kw": 28.0,
    "wind_mean_kw": 40.0, "wind_std_kw": 18.0,
    "demand_median_kg_h": 7.5, "demand_sigma": 0.35,
    "renewable_drought_prob": 0.0, "renewable_drought_scale": [0.3, 0.6],
    "demand_surge_prob": 0.0, "demand_surge_scale": [1.3, 1.8],
    "plant_outage_prob": 0.0, "external_cut_prob": 0.0,
    "storage_derate_prob": 0.0, "storage_derate_scale": [0.5, 0.8],
}

EVENT_KEYS = ["drought", "surge", "plant_outage", "external_cut", "storage_derate"]


def scenario_model(params):
    m = dict(_DEFAULT_MODEL)
    m.update(params.get("monte_carlo", {}).get("scenario_model", {}))
    return m


def generate_scenarios(n, params, seed=0):
    m = scenario_model(params)
    pool = load_scenario_pool(params)
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        if pool is not None:
            j = int(rng.integers(0, len(pool["demand"])))
            solar, wind, demand = float(pool["solar"][j]), float(pool["wind"][j]), float(pool["demand"][j])
        else:
            solar = max(0.0, rng.normal(m["solar_mean_kw"], m["solar_std_kw"]))
            wind = max(0.0, rng.normal(m["wind_mean_kw"], m["wind_std_kw"]))
            demand = max(0.5, rng.lognormal(mean=np.log(m["demand_median_kg_h"]), sigma=m["demand_sigma"]))
        drought = rng.random() < m["renewable_drought_prob"]
        d_scale = rng.uniform(*m["renewable_drought_scale"])
        surge = rng.random() < m["demand_surge_prob"]
        s_scale = rng.uniform(*m["demand_surge_scale"])
        outage = rng.random(3) < m["plant_outage_prob"]
        ext_cut = rng.random() < m["external_cut_prob"]
        derate = rng.random() < m["storage_derate_prob"]
        der_scale = rng.uniform(*m["storage_derate_scale"])
        if drought:
            solar, wind = solar * d_scale, wind * d_scale
        if surge:
            demand = demand * s_scale
        rows.append(
            {
                "scenario": i + 1,
                "renewable_generation": solar + wind,
                "solar": solar,
                "wind": wind,
                "demand": demand,
                "plant_ok": (~outage).astype(float).tolist(),
                "external_scale": 0.0 if ext_cut else 1.0,
                "storage_derate": der_scale if derate else 1.0,
                "drought": int(drought),
                "surge": int(surge),
                "plant_outage": int(outage.any()),
                "external_cut": int(ext_cut),
                "storage_derate_event": int(derate),
            }
        )
    return rows


def wilson_ci(k, n, z=1.96):
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    den = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return float(centre - half), float(centre + half)


def run_monte_carlo(params, ga_cfg, n_scenarios, threshold=0.95, seed=0, ga=None, fixed_x=None,
                    re_scaling=1.0, storage_scaling=1.0):
    scenarios = generate_scenarios(n_scenarios, params, seed=seed)
    if ga is None and fixed_x is None:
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
                "drought": sc["drought"],
                "surge": sc["surge"],
                "plant_outage": sc["plant_outage"],
                "external_cut": sc["external_cut"],
                "storage_derate_event": sc["storage_derate_event"],
            }
        )
    p_success = n_success / max(n_scenarios, 1)
    return results, p_success


def summarize_mc(results, threshold=0.95, target=0.95, name=""):
    n = len(results)
    k = int(sum(r["success"] for r in results))
    lo, hi = wilson_ci(k, n)
    sat = np.array([float(r["demand_satisfaction"]) for r in results])
    return {
        "design": name,
        "n_scenarios": n,
        "success_threshold": threshold,
        "p_success": k / max(n, 1),
        "ci95_low": lo,
        "ci95_high": hi,
        "meets_target": int(lo >= target),
        "mean_satisfaction": float(sat.mean()),
        "p05_satisfaction": float(np.percentile(sat, 5)),
        "mean_h2_cost": float(np.mean([r["h2_cost"] for r in results])),
        "mean_total_cost": float(np.mean([r["total_cost"] for r in results])),
        "mean_co2_kg": float(np.mean([r["co2_kg"] for r in results])),
    }


def event_breakdown(results, name=""):
    """P(success) conditional on each disruption type (documents how disruptions affect the design)."""
    rows = []
    flags = ["drought", "surge", "plant_outage", "external_cut", "storage_derate_event"]
    for f in flags:
        sel = [r for r in results if int(r[f]) == 1]
        rows.append({"design": name, "event": f, "n": len(sel),
                     "p_success": float(np.mean([r["success"] for r in sel])) if sel else float("nan")})
    none = [r for r in results if not any(int(r[f]) for f in flags)]
    rows.append({"design": name, "event": "no_disruption", "n": len(none),
                 "p_success": float(np.mean([r["success"] for r in none])) if none else float("nan")})
    return rows


def design_robust_supply_chain(params, seed=5):
    """Chance-constrained GA on an in-sample scenario set (independent of the validation set)."""
    mc = params["monte_carlo"]
    thr = float(mc["success_threshold"])
    target = float(mc.get("success_probability_target", 0.95)) + float(mc.get("design_margin", 0.02))
    train = generate_scenarios(int(mc.get("design_train_scenarios", 600)), params,
                               seed=int(mc.get("design_train_seed", 1234)))
    ga = SupplyChainGA(params, params["ga"], seed=seed)
    return ga.optimize_robust(train, threshold=thr, target=min(target, 0.999))


MC_KEYS = [
    "scenario", "renewable_generation", "hydrogen_production", "demand", "demand_satisfaction", "success",
    "total_cost", "h2_cost", "co2_kg", "shortage",
    "drought", "surge", "plant_outage", "external_cut", "storage_derate_event",
]


def save_mc(results, path):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=MC_KEYS)
        w.writeheader()
        for r in results:
            w.writerow({k: r.get(k, "") for k in MC_KEYS})
