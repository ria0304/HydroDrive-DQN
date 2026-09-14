#!/usr/bin/env python3
"""Rerun NSGA-II, GA, Monte Carlo and figures using already-trained DQN weights."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.params import load_params, ensure_dirs, RESULTS_DIR, FIGURES_DIR, MODELS_DIR
from src.environment import FCEVEnvironment
from src.dqn import DQNAgent, rollout
from src.baselines import RuleBasedEMS
from src.milp_like import MILPStyleEMS
from src.myopic import WeightedMyopicEMS
from src.nsga2 import NSGA2
from src.supply_chain import SupplyChainGA, save_supply_results
from src.monte_carlo import run_monte_carlo, save_mc
from src.io_csv import write_csv, EMS_FIELDS, read_csv
from src import plots
from src.run_all import cheap_eval, eval_named, _weights


def load_agent(path, env, cfg, seed=0):
    from src.nn import MLP
    agent = DQNAgent(env.state_dim, env.n_actions, cfg, seed=seed)
    net = MLP.load(str(path), lr=cfg.get("lr", 8e-4))
    agent.q.copy_from(net)
    agent.q_tgt.copy_from(net)
    return agent


def main():
    ensure_dirs()
    params = load_params()
    cycle = "WLTP"
    w0 = _weights(params)
    cfg = dict(params["dqn"])

    summaries = {}
    traces = {}
    metrics = {}

    env_rule = FCEVEnvironment(params, cycle_name=cycle, seed=0, context_mode="vehicle")
    summaries["Rule-based EMS"], traces["Rule-based EMS"], metrics["Rule-based EMS"] = eval_named(
        params, "rule_based", env_rule, RuleBasedEMS(env_rule), w0, False, cycle
    )

    env_milp = FCEVEnvironment(params, cycle_name=cycle, seed=0, context_mode="full")
    summaries["MILP-style"], traces["MILP-style"], metrics["MILP-style"] = eval_named(
        params, "milp", env_milp, MILPStyleEMS(env_milp), w0, False, cycle
    )

    env_std = FCEVEnvironment(params, cycle_name=cycle, seed=0, context_mode="vehicle")
    std = load_agent(MODELS_DIR / "standard_dqn.npz", env_std, cfg, 11)
    summaries["Standard DQN"], traces["Standard DQN"], metrics["Standard DQN"] = eval_named(
        params, "standard_dqn", env_std, std, w0, False, cycle
    )

    env_adp = FCEVEnvironment(params, cycle_name=cycle, seed=0, context_mode="full")
    adp = load_agent(MODELS_DIR / "adaptive_dqn.npz", env_adp, cfg, 33)
    summaries["Adaptive DQN"], traces["Adaptive DQN"], metrics["Adaptive DQN"] = eval_named(
        params, "adaptive_dqn", env_adp, adp, w0, True, cycle
    )

    print("=== NSGA-II (with resilience) ===", flush=True)
    nsga = NSGA2(lambda w: cheap_eval(params, w, cycle="US06", seed=2, adaptive=True),
                 params["nsga2"], seed=7, with_resilience=True)
    pareto, knee, hist = nsga.run(log_path=RESULTS_DIR / "pareto_front.csv")
    write_csv(RESULTS_DIR / "nsga2_history.csv", hist)
    knee_w, knee_obj = knee
    print("Knee", knee_w, knee_obj, flush=True)

    print("=== NSGA-II (without resilience) ===", flush=True)
    nsga0 = NSGA2(lambda w: cheap_eval(params, w, cycle="US06", seed=2, adaptive=False),
                  params["nsga2"], seed=8, with_resilience=False)
    pareto0, _, _ = nsga0.run(log_path=RESULTS_DIR / "pareto_front_no_resilience.csv")

    env_prop = FCEVEnvironment(params, cycle_name=cycle, seed=0, context_mode="full")
    summaries["Proposed framework"], traces["Proposed framework"], metrics["Proposed framework"] = eval_named(
        params, "proposed", env_prop, WeightedMyopicEMS(env_prop, knee_w, adaptive=True), knee_w, True, cycle
    )

    write_csv(RESULTS_DIR / "ems_results.csv", traces["Proposed framework"], EMS_FIELDS + [
        "H_avail", "C_H2", "P_RE", "demand", "H_store", "reward", "risk"
    ])

    print("=== Hydrogen supply-chain GA ===", flush=True)
    ga = SupplyChainGA(params, params["ga"], seed=5)
    info_sc = {"renewable_generation": 110.0, "demand": 8.0, "resilience_penalty": 80.0}
    best_x, _, info = ga.optimize(info_sc)
    ga_c = SupplyChainGA(params, params["ga"], seed=6)
    x_nr, _, info_nr = ga_c.optimize({"renewable_generation": 110.0, "demand": 8.0, "resilience_penalty": 1.0})
    save_supply_results([info, info_nr], RESULTS_DIR / "supply_chain_results.csv")
    print("resilience GA", info["configuration"], info["total_cost"], "sat", info["demand_satisfaction"])
    print("cheap GA", info_nr["configuration"], info_nr["total_cost"], "sat", info_nr["demand_satisfaction"])

    n_mc = int(params["monte_carlo"]["n_scenarios"])
    thr = float(params["monte_carlo"]["success_threshold"])
    mc_res, p_s = run_monte_carlo(params, params["ga"], n_mc, threshold=thr, seed=99, fixed_x=best_x)
    save_mc(mc_res, RESULTS_DIR / "monte_carlo_results.csv")
    mc0, p0 = run_monte_carlo(params, params["ga"], n_mc, threshold=thr, seed=99, fixed_x=x_nr)
    save_mc(mc0, RESULTS_DIR / "monte_carlo_no_resilience.csv")
    print(f"P success R={p_s:.4f}  NR={p0:.4f}", flush=True)

    write_csv(RESULTS_DIR / "performance_comparison.csv", list(summaries.values()))

    adp_log = read_csv(RESULTS_DIR / "dqn_training.csv")
    for r in adp_log:
        for k in r:
            if k != "episode":
                try:
                    r[k] = float(r[k])
                except Exception:
                    pass
            else:
                r[k] = int(float(r[k]))

    plots.fig_architecture(FIGURES_DIR / "fig1_architecture.png")
    plots.fig_dqn_training(adp_log, FIGURES_DIR / "fig2_dqn_training.png")
    plots.fig_power_split(traces["Proposed framework"], FIGURES_DIR / "fig3_power_split.png")
    plots.fig_soc(traces["Proposed framework"], FIGURES_DIR / "fig4_soc.png")
    h2_map = {k: metrics[k] for k in ["Rule-based EMS", "Standard DQN", "Adaptive DQN", "Proposed framework"]}
    plots.fig_h2_bar(h2_map, FIGURES_DIR / "fig5_h2_comparison.png")
    plots.fig_adaptive_vs_std(metrics["Standard DQN"], metrics["Proposed framework"], FIGURES_DIR / "fig6_adaptive_vs_std.png")
    plots.fig_pareto(pareto, FIGURES_DIR / "fig7_pareto.png")
    plots.fig_tradeoff(pareto, FIGURES_DIR / "fig8_tradeoff.png")
    plots.fig_ga_config(info, FIGURES_DIR / "fig9_ga_supply.png")
    plots.fig_mc_hist(mc_res, FIGURES_DIR / "fig10_monte_carlo.png", threshold=thr)
    plots.fig_framework_compare(
        {
            "MILP-style": metrics["MILP-style"],
            "Rule-based": metrics["Rule-based EMS"],
            "Standard DQN": metrics["Standard DQN"],
            "Proposed": metrics["Proposed framework"],
        },
        FIGURES_DIR / "fig11_framework.png",
    )

    prev = {}
    sp = RESULTS_DIR / "summary.json"
    if sp.exists():
        prev = json.loads(sp.read_text())
    report = {
        "elapsed_s": prev.get("elapsed_s", 0),
        "cycle": cycle,
        "knee_weights": knee_w,
        "p_success_resilience": p_s,
        "p_success_no_resilience": p0,
        "summaries": summaries,
        "ga": {k: info[k] for k in info if k not in ("plants", "stores", "routes")},
        "pareto_size": len(pareto),
        "pareto_size_no_resilience": len(pareto0),
    }
    with open(RESULTS_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=float)
    print(json.dumps({k: summaries[k] for k in summaries}, indent=2, default=float))


if __name__ == "__main__":
    main()
