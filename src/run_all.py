#!/usr/bin/env python3
"""Matched multi-seed training of Adaptive DQN, NSGA-II / GA / Monte Carlo."""

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.params import load_params, ensure_dirs, RESULTS_DIR, FIGURES_DIR, MODELS_DIR
from src.environment import FCEVEnvironment
from src.dqn import DQNAgent, train_dqn, rollout, convergence_summary
from src.baselines import RuleBasedEMS
from src.milp_like import MILPStyleEMS
from src.myopic import WeightedMyopicEMS
from src.nsga2 import NSGA2
from src.supply_chain import SupplyChainGA, save_supply_results, evaluate_chromosome, _config_label
from src.monte_carlo import (run_monte_carlo, save_mc, generate_scenarios, design_robust_supply_chain,
                             summarize_mc, event_breakdown)
from src.io_csv import write_csv, EMS_FIELDS
from src import plots
from src.driving_cycles import CYCLES, cycle_summary


def _weights(params, override=None):
    w = dict(params["reward_base_weights"])
    if override:
        w.update(override)
    return w


def _policy_rollout(env, agent_or_fn, weights, adaptive):
    if hasattr(agent_or_fn, "act"):
        fn = lambda s, _a=agent_or_fn: _a.act(s, greedy=True)
    else:
        fn = agent_or_fn
    return rollout(env, fn, weights, adaptive=adaptive)


def _count_constraint_violations(trace, params):
    fc = params["fuel_cell"]
    bat = params["battery"]
    ramp = fc["ramp_max_kw_s"]
    ramp_viol = 0
    balance_viol = 0
    soc_viol = 0
    prev_p_fc = 0.0
    for row in trace:
        p_fc = float(row["P_fc"])
        if abs(p_fc - prev_p_fc) > ramp + 1e-6:
            ramp_viol += 1
        if float(row.get("balance_ok", 1.0)) < 0.5:
            balance_viol += 1
        if row["SOC"] < bat["soc_min"] - 1e-6 or row["SOC"] > bat["soc_max"] + 1e-6:
            soc_viol += 1
        prev_p_fc = p_fc
    return {
        "fc_ramp_violations": ramp_viol,
        "power_balance_errors": balance_viol,
        "soc_violations": soc_viol,
    }


def cheap_eval_stress(params, weights, cycle="US06", seed=1, adaptive=True):
    """Evaluate a weight vector over normal + stressed conditions so that the
    resilience objectives (P_unmet, H_shortage) and the durability objectives
    (deg_index, fc_starts_mean) genuinely separate candidates.
    Stress severity is configured in params["stress_eval"]."""
    st = params.get("stress_eval", {})
    low_re = float(st.get("low_re_scale", 0.4))
    low_h2 = float(st.get("low_h2_price_scale", 0.55))
    surge = float(st.get("demand_surge_scale", 2.0))
    store_init = float(st.get("store_init_scale", 0.15))
    store_max = float(st.get("store_max_scale", 0.5))
    scenarios = [
        # tag, re_scale, h2_scale, demand_scale, store_init_scale, store_max_scale
        ("normal", 1.0, 1.0, 1.0, 1.0, 1.0),
        ("low_re", low_re, 1.0, 1.0, 1.0, 1.0),
        ("low_h2", 1.0, low_h2, 1.0, store_init, store_max),
        ("demand_surge", 1.0, 1.0, surge, store_init, store_max),
    ]
    objs = []
    extras = []
    for tag, re_scale, h2_scale, dem_scale, s_init, s_max in scenarios:
        env = FCEVEnvironment(params, cycle_name=cycle, seed=seed, context_mode="full")
        env.p_re = env.p_re * re_scale
        env.p_solar = env.p_solar * re_scale
        env.p_wind = env.p_wind * re_scale
        env.h2_price = env.h2_price * (0.7 + 0.6 * h2_scale)
        env.station_demand = env.station_demand * dem_scale
        env.h_store_max = env.h_store_max * s_max
        env.h_store_init_scale = s_init
        policy = WeightedMyopicEMS(env, weights, adaptive=adaptive)
        _, m, trace, _ = _policy_rollout(env, policy, weights, adaptive=adaptive)
        objs.append(
            np.array(
                [m["cost_usd"], m["co2_kg"], m["energy_loss_kwh"], m["p_unmet_kwh"], m["h_shortage_kg"],
                 m["degradation"], m["fc_starts"]],
                dtype=float,
            )
        )
        extras.append(
            {
                "h2_kg": m["h2_kg"],
                "degradation": m["degradation"],
                "fc_starts": m["fc_starts"],
                "risk_raw": m["risk"],
                "p_unmet_kwh": m["p_unmet_kwh"],
                "h_shortage_kg": m["h_shortage_kg"],
            }
        )
    mean_obj = np.mean(np.array(objs), axis=0)
    extra = {
        "h2_kg_normal": extras[0]["h2_kg"],
        "h2_kg_stress": extras[1]["h2_kg"],
        "degradation": extras[0]["degradation"],
        "fc_starts_normal": extras[0]["fc_starts"],
        "risk_normal": extras[0]["risk_raw"],
        "risk_stress": float(np.max([e["risk_raw"] for e in extras[1:]])),
        "p_unmet_kwh": float(mean_obj[3]),
        "h_shortage_kg": float(mean_obj[4]),
    }
    return mean_obj, extra


def train_agent(params, name, context_mode, adaptive, episodes, cycle, seed):
    env = FCEVEnvironment(params, cycle_name=cycle, seed=seed, context_mode=context_mode)
    cfg = dict(params["dqn"])
    agent = DQNAgent(env.state_dim, env.n_actions, cfg, seed=seed)
    agent.mode_name = name
    log = RESULTS_DIR / f"train_logs" / f"dqn_{name}_seed{seed}.csv"
    rows = train_dqn(
        env,
        agent,
        _weights(params),
        episodes=episodes,
        adaptive=adaptive,
        log_path=log,
        stride=int(cfg.get("stride", 2)),
        randomize_context=bool(cfg.get("domain_randomization", True)),
        ctx_seed=seed,
    )
    agent.save(MODELS_DIR / f"{name}_seed{seed}.npz")
    return agent, rows, env


def eval_named(params, name, env, actor, weights, adaptive):
    total_r, m, trace, soc = _policy_rollout(env, actor, weights, adaptive)
    viol = _count_constraint_violations(trace, params)
    summary = {
        "name": name,
        "reward": total_r,
        "h2_kg": m["h2_kg"],
        "cost_usd": m["cost_usd"],
        "co2_kg": m["co2_kg"],
        "energy_loss_kwh": m["energy_loss_kwh"],
        "degradation": m["degradation"],
        "risk": m["risk"],
        "p_unmet_kwh": m["p_unmet_kwh"],
        "h_shortage_kg": m["h_shortage_kg"],
        "final_soc": soc,
        "fc_starts": m["fc_starts"],
        "grid_kwh": m["grid_kwh"],
        "fc_ramp_violations": viol["fc_ramp_violations"],
        "power_balance_errors": viol["power_balance_errors"],
        "soc_violations": viol["soc_violations"],
    }
    return summary, trace, m


def _agg_seed_rows(rows):
    per_key = {}
    for r in rows:
        key = (r.get("seed"), r.get("name"))
        per_key.setdefault(key, []).append(r)
    numeric_keys = set()
    for r in rows:
        for k, v in r.items():
            if k in ("seed", "name", "cycle", "scenario"):
                continue
            try:
                float(v)
                numeric_keys.add(k)
            except (TypeError, ValueError):
                pass
    out = []
    for (seed, name), rs in sorted(per_key.items(), key=lambda kv: (kv[0][1] or "", kv[0][0] or 0)):
        agg = {}
        for k in sorted(numeric_keys):
            vals = [float(r[k]) for r in rs if r.get(k) is not None]
            if not vals:
                continue
            agg[k] = float(np.mean(vals))
            agg[k + "_std"] = float(np.std(vals))
        agg["seed"] = seed
        agg["name"] = name
        agg["cycle"] = rs[0].get("cycle", "")
        if "scenario" in rs[0]:
            agg["scenario"] = rs[0]["scenario"]
        out.append(agg)
    return out


def _cross_seed_stats(rows):
    """Aggregate mean +/- std across seeds for a model name."""
    by_name = {}
    for r in rows:
        if r["name"] not in by_name:
            by_name[r["name"]] = []
        by_name[r["name"]].append(r)
    numeric_keys = set()
    for r in rows:
        for k, v in r.items():
            if k in ("seed", "name", "cycle", "scenario"):
                continue
            try:
                float(v)
                numeric_keys.add(k)
            except (TypeError, ValueError):
                pass
    out = []
    for name, rs in sorted(by_name.items()):
        agg = {"name": name, "n_seeds": len(rs)}
        for k in sorted(numeric_keys):
            vals = [float(r[k]) for r in rs if r.get(k) is not None]
            if not vals:
                continue
            agg[k] = float(np.mean(vals))
            agg[k + "_std"] = float(np.std(vals))
        out.append(agg)
    return out


def _legacy_reference_rows(results_dir):
    """Pre-upgrade (fixed-reserve) numbers preserved from a previous run's CSVs."""
    import csv as _csv
    rows = []
    ssp = results_dir / "stress_scenarios_summary.csv"
    if ssp.exists():
        with open(ssp, newline="", encoding="utf-8") as f:
            for r in _csv.DictReader(f):
                if r["scenario"] == "Compound stress":
                    rows.append(
                        {
                            "metric": "legacy_compound_stress",
                            "name": r["name"],
                            "h2_kg": r["h2_kg"],
                            "cost_usd": r["cost_usd"],
                            "co2_kg": r["co2_kg"],
                            "risk": r["risk"],
                        }
                    )
    jp = results_dir / "summary.json"
    if jp.exists():
        with open(jp, "r", encoding="utf-8") as f:
            js = json.load(f)
        for r in js.get("progression_summary", []):
            if r["name"] in ("Proposed framework", "Standard DQN"):
                rows.append(
                    {
                        "metric": "legacy_wltp_normal",
                        "name": r["name"],
                        "h2_kg": r["h2_kg"],
                        "cost_usd": r["cost_usd"],
                        "co2_kg": r["co2_kg"],
                        "risk": r["risk"],
                        "final_soc": r["final_soc"],
                    }
                )
    return rows


def _compound_stress_env(params, mode):
    """The exact shared compound+storage scenario used for the diagnostic and k-sweep."""
    env = FCEVEnvironment(params, cycle_name="US06", seed=3, context_mode=mode)
    env.p_re = env.p_re * 0.5
    env.p_solar = env.p_solar * 0.5
    env.p_wind = env.p_wind * 0.5
    env.h2_price = env.h2_price * (0.7 + 0.6 * 0.55)
    env.station_demand = env.station_demand * 1.6
    env.h_store_max = env.h_store_max * 0.5
    return env


def _eval_detailed(env, actor, weights, adaptive):
    """Detailed rollout on a compound-stress env: H2, storage, SOC, demand satisfaction."""
    s = env.reset()
    done = False
    while not done:
        a = actor.act(s, greedy=True)
        s, r, done, _ = env.step(a, weights, adaptive=adaptive)
    m = env.metrics
    veh_dem_kwh = sum(float(x["P_demand"]) for x in env.trace) * env.dt / 3600.0
    h_req_kg = m["h2_kg"] + sum(float(x["demand"]) for x in env.trace) * env.dt / 3600.0
    power_sat = 1.0 - m["p_unmet_kwh"] / max(veh_dem_kwh, 1e-9)
    dem_sat_h2 = 1.0 - m["h_shortage_kg"] / max(h_req_kg, 1e-9)
    mean_soc = float(np.mean([x["SOC"] for x in env.trace]))
    return {
        "h2_kg": m["h2_kg"],
        "cost_usd": m["cost_usd"],
        "co2_kg": m["co2_kg"],
        "final_soc": env.soc,
        "mean_soc": mean_soc,
        "h_store": env.h_store,
        "p_unmet_kwh": m["p_unmet_kwh"],
        "h_shortage_kg": m["h_shortage_kg"],
        "dem_sat_h2": dem_sat_h2,
        "power_sat": power_sat,
        "energy_loss_kwh": m["energy_loss_kwh"],
        "degradation": m["degradation"],
    }


def _parse_args(argv=None):
    ap = argparse.ArgumentParser(description="HydroDrive-DQN full pipeline")
    ap.add_argument("--quick", action="store_true", help="smoke test: few episodes/seeds, small MC and NSGA-II")
    ap.add_argument("--episodes", type=int, default=None, help="DQN training episodes (default: params)")
    ap.add_argument("--finetune-episodes", type=int, default=None, help="episodes per reserve-k fine-tune")
    ap.add_argument("--seeds", type=int, default=None, help="use only the first N seeds")
    ap.add_argument("--mc", type=int, default=None, help="Monte Carlo scenarios")
    return ap.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    t0 = time.time()
    ensure_dirs()
    (RESULTS_DIR / "train_logs").mkdir(parents=True, exist_ok=True)
    params = load_params()
    if args.quick:
        params["dqn"]["episodes"] = 6
        params["dqn"]["finetune_episodes"] = 3
        params["experiment"]["seeds"] = params["experiment"]["seeds"][:2]
        params["experiment"]["reserve_k_values"] = [0.0, 1.0]
        params["monte_carlo"]["n_scenarios"] = 1000
        params["nsga2"]["pop_size"] = 12
        params["nsga2"]["n_gen"] = 4
    if args.episodes is not None:
        params["dqn"]["episodes"] = args.episodes
    if args.finetune_episodes is not None:
        params["dqn"]["finetune_episodes"] = args.finetune_episodes
    if args.seeds is not None:
        params["experiment"]["seeds"] = params["experiment"]["seeds"][: args.seeds]
    if args.mc is not None:
        params["monte_carlo"]["n_scenarios"] = args.mc
    exp = params["experiment"]
    seeds = [int(s) for s in exp["seeds"]]
    episodes = int(params["dqn"]["episodes"])
    base_cycle = exp["training_cycle"]
    eval_cycles = list(exp["eval_cycles"])
    w0 = _weights(params)

    legacy_backup = MODELS_DIR / "legacy_fixed_reserve"
    legacy_backup.mkdir(parents=True, exist_ok=True)
    for seed in seeds:
        for base in ["proposed_seed", "adaptive_dqn_seed", "dqn_h2_seed", "dqn_h2re_seed", "standard_dqn_seed"]:
            src = MODELS_DIR / f"{base}{seed}.npz"
            dst = legacy_backup / f"{base}{seed}.npz"
            if src.exists() and not dst.exists():
                shutil.copy2(src, dst)

    results = {"per_seed": [], "violations": [], "convergence": []}

    print("=== Driving cycle summaries ===", flush=True)
    cyc_rows = [cycle_summary(n) for n in CYCLES]
    write_csv(RESULTS_DIR / "driving_cycles.csv", cyc_rows)

    print("=== Progressive model training (shared protocol) ===", flush=True)
    base_summary = {}

    for seed in seeds:
        for name, cmode, tag, adaptive in [
            ("Standard DQN", "vehicle", "standard_dqn", False),
            ("DQN + H2", "h2", "dqn_h2", False),
            ("DQN + H2 + Renewables", "h2re", "dqn_h2re", False),
            ("Adaptive DQN", "full", "adaptive_dqn", True),
        ]:
            print(f"--- {name} (seed {seed}) ---", flush=True)
            agent, rows, _ = train_agent(
                params, tag, cmode, adaptive, episodes, base_cycle, seed
            )
            results["convergence"].append({"name": name, "seed": seed, **convergence_summary(rows)})
            cmode_eval = "vehicle" if cmode == "vehicle" else cmode
            env_eval = FCEVEnvironment(params, cycle_name=base_cycle, seed=0, context_mode=cmode_eval)
            s, trace, _ = eval_named(params, name, env_eval, agent, w0, adaptive)
            row = {"seed": seed, "cycle": base_cycle, **s}
            results["per_seed"].append(row)
            results["violations"].append(
                {
                    "name": name,
                    "seed": seed,
                    "fc_ramp_violations": s["fc_ramp_violations"],
                    "power_balance_errors": s["power_balance_errors"],
                    "soc_violations": s["soc_violations"],
                }
            )
            if seed == seeds[0]:
                base_summary[name] = (s, trace)
                write_csv(RESULTS_DIR / "ems_results.csv", trace, EMS_FIELDS + [
                    "H_avail", "C_H2", "P_RE", "demand", "H_store", "reward", "risk"
                ])

    write_csv(RESULTS_DIR / "progression_per_seed.csv", _agg_seed_rows(results["per_seed"]))
    write_csv(RESULTS_DIR / "progression_summary.csv", _cross_seed_stats(results["per_seed"]))
    write_csv(RESULTS_DIR / "constraint_violations.csv", results["violations"])
    write_csv(RESULTS_DIR / "training_convergence.csv", results["convergence"])

    print("=== Baseline: Rule-based EMS ===", flush=True)
    env_rule = FCEVEnvironment(params, cycle_name=base_cycle, seed=0, context_mode="vehicle")
    rule = RuleBasedEMS(env_rule)
    s_rule, trace_rule, _ = eval_named(params, "Rule-based EMS", env_rule, rule, w0, False)
    results["per_seed"].append({"seed": 0, "cycle": base_cycle, **s_rule})

    print("=== Baseline: MILP-style ===", flush=True)
    env_milp = FCEVEnvironment(params, cycle_name=base_cycle, seed=0, context_mode="full")
    milp = MILPStyleEMS(env_milp)
    s_milp, _, _ = eval_named(params, "MILP-style", env_milp, milp, w0, False)
    results["per_seed"].append({"seed": 0, "cycle": base_cycle, **s_milp})

    print("=== NSGA-II (stress-aware, with resilience) ===", flush=True)
    def eval_w_stress(w):
        return cheap_eval_stress(params, w, cycle="US06", seed=2, adaptive=True)

    nsga = NSGA2(eval_w_stress, params["nsga2"], seed=7, with_resilience=True)
    pareto, knee, hist = nsga.run(log_path=RESULTS_DIR / "pareto_front.csv")
    write_csv(RESULTS_DIR / "nsga2_history.csv", hist)
    write_csv(RESULTS_DIR / "nsga2_diagnostics.csv", nsga.diagnostics)
    knee_w, knee_obj = knee
    print("Knee weights", knee_w, "objs", knee_obj, flush=True)
    pv_unmet = [p["P_unmet"] for p in pareto]
    pv_hshort = [p["H_shortage"] for p in pareto]
    print(
        f"Pareto shortage spread: P_unmet min={min(pv_unmet):.4f} max={max(pv_unmet):.4f} "
        f"unique={len(set(round(v, 4) for v in pv_unmet))} | "
        f"H_shortage min={min(pv_hshort):.4f} max={max(pv_hshort):.4f} "
        f"unique={len(set(round(v, 4) for v in pv_hshort))}",
        flush=True,
    )

    print("=== NSGA-II (stress-aware, without resilience weight) ===", flush=True)
    nsga0 = NSGA2(eval_w_stress, params["nsga2"], seed=8, with_resilience=False)
    pareto0, knee0, hist0 = nsga0.run(log_path=RESULTS_DIR / "pareto_front_no_resilience.csv")
    write_csv(RESULTS_DIR / "nsga2_diagnostics_no_resilience.csv", nsga0.diagnostics)

    # --- Preserve pre-upgrade (fixed-reserve) reference ---------------------
    print("=== Pre-upgrade reference: fixed-reserve Proposed (legacy) ===", flush=True)
    legacy_rows = _legacy_reference_rows(RESULTS_DIR)
    write_csv(RESULTS_DIR / "legacy_proposed_reference.csv", legacy_rows)

    # --- Dynamic-reserve k-sweep (Proposed retrained per k) -----------------
    print("=== Dynamic-reserve k-sweep (NSGA-II knee retrain per k) ===", flush=True)
    cfg_dqn = dict(params["dqn"])
    rsv = params["reserve"]
    full_env0 = FCEVEnvironment(params, cycle_name=base_cycle, seed=0, context_mode="full")
    veh_env0 = FCEVEnvironment(params, cycle_name=base_cycle, seed=0, context_mode="vehicle")

    # Standard DQN (retrained, k=0) baseline on the SAME compound scenario
    std_metrics = {}
    for seed in seeds:
        st = DQNAgent.load(
            MODELS_DIR / f"standard_dqn_seed{seed}.npz",
            veh_env0.state_dim, veh_env0.n_actions, cfg_dqn, seed=seed,
        )
        std_metrics[seed] = _eval_detailed(_compound_stress_env(params, "vehicle"), st, w0, False)
    std_base = {k: float(np.mean([std_metrics[s][k] for s in seeds])) for k in std_metrics[seeds[0]]}

    ft_eps = int(cfg_dqn.get("finetune_episodes", episodes))
    k_values = [float(v) for v in exp.get("reserve_k_values", [0.0, 0.25, 0.5, 0.75, 1.0])]
    sweep_rows = []
    sweep_per_seed = []
    k_models = {}
    for k in k_values:
        params["reserve"]["soc_reserve_k"] = k
        tag = f"proposed_k{int(round(k * 100))}"
        k_agents = {}
        for seed in seeds:
            print(f"--- Dynamic-reserve proposed k={k} (seed {seed}) ---", flush=True)
            env_tr = FCEVEnvironment(params, cycle_name=base_cycle, seed=0, context_mode="full")
            ag = DQNAgent(env_tr.state_dim, env_tr.n_actions, cfg_dqn, seed=seed + 1000)
            ag.mode_name = tag
            warm = DQNAgent.load(
                MODELS_DIR / f"adaptive_dqn_seed{seed}.npz",
                env_tr.state_dim, env_tr.n_actions, cfg_dqn, seed=seed + 1,
            )
            ag.q.copy_from(warm.q)
            ag.q_tgt.copy_from(warm.q)
            train_dqn(
                env_tr, ag, knee_w, episodes=ft_eps, adaptive=True,
                log_path=RESULTS_DIR / "train_logs" / f"{tag}_seed{seed}.csv",
                stride=int(cfg_dqn.get("stride", 2)),
                randomize_context=bool(cfg_dqn.get("domain_randomization", True)),
                ctx_seed=seed, epsilon_start=0.2,
            )
            ag.save(MODELS_DIR / f"{tag}_seed{seed}.npz")
            k_agents[seed] = ag
        k_models[k] = k_agents
        k_rows = []
        for seed in seeds:
            mm = _eval_detailed(_compound_stress_env(params, "full"), k_agents[seed], knee_w, True)
            mm["seed"] = seed
            mm["k"] = k
            mm["name"] = "Proposed framework"
            k_rows.append(mm)
            sweep_per_seed.append(mm)
        agg = {}
        for kk in ["h2_kg", "cost_usd", "co2_kg", "final_soc", "mean_soc", "h_store",
                   "p_unmet_kwh", "h_shortage_kg", "dem_sat_h2", "power_sat",
                   "energy_loss_kwh", "degradation"]:
            agg[kk] = float(np.mean([r[kk] for r in k_rows]))
            agg[kk + "_std"] = float(np.std([r[kk] for r in k_rows]))
        sweep_rows.append({"k": k, **agg})
    params["reserve"]["soc_reserve_k"] = k_values[-1]

    # Smallest k meeting the resilience target within the H2 budget;
    # fall back to the smallest k (minimum reserve -> minimum H2) if none qualify.
    best_k = k_values[0]
    for k in k_values:
        row = next(r for r in sweep_rows if r["k"] == k)
        meets = (
            row["p_unmet_kwh"] <= rsv["target_p_unmet_kwh"]
            and row["h2_kg"] <= rsv["h2_budget_rel"] * std_base["h2_kg"]
        )
        if meets:
            best_k = k
            break
    params["reserve"]["soc_reserve_k"] = best_k
    print(f"Selected reserve strength k = {best_k}", flush=True)
    write_csv(RESULTS_DIR / "reserve_k_sweep.csv", sweep_rows)
    write_csv(RESULTS_DIR / "reserve_k_sweep_per_seed.csv", sweep_per_seed)

    print("=== Proposed framework (selected k) per seed on base cycle ===", flush=True)
    proposed_agents = k_models[best_k]
    proposed_tag = f"proposed_k{int(round(best_k * 100))}"
    proposed_summaries = {}
    for seed in seeds:
        print(f"--- Proposed framework (k={best_k}, seed {seed}) ---", flush=True)
        env_eval = FCEVEnvironment(params, cycle_name=base_cycle, seed=0, context_mode="full")
        s, trace, _ = eval_named(params, "Proposed framework", env_eval, proposed_agents[seed], knee_w, True)
        results["per_seed"].append({"seed": seed, "cycle": base_cycle, **s})
        results["violations"].append(
            {
                "name": "Proposed framework",
                "seed": seed,
                "fc_ramp_violations": s["fc_ramp_violations"],
                "power_balance_errors": s["power_balance_errors"],
                "soc_violations": s["soc_violations"],
            }
        )
        proposed_summaries[seed] = (s, trace)
        if seed == seeds[0]:
            write_csv(RESULTS_DIR / "ems_results_proposed.csv", trace, EMS_FIELDS + [
                "H_avail", "C_H2", "P_RE", "demand", "H_store", "SOC_target", "R_risk",
                "reward", "risk"
            ])

    write_csv(RESULTS_DIR / "performance_per_seed.csv", _agg_seed_rows(results["per_seed"]))
    perf_stats = _cross_seed_stats(results["per_seed"])
    write_csv(RESULTS_DIR / "performance_summary.csv", perf_stats)

    # Side-cost report (reviewer comment 3): durability cost of adaptivity, relative to references
    by_name = {r["name"]: r for r in perf_stats}
    side_rows = []
    for ref in ["Standard DQN", "DQN + H2 + Renewables", "Adaptive DQN"]:
        if ref in by_name and "Proposed framework" in by_name:
            for sysname in ["Adaptive DQN", "Proposed framework"]:
                if sysname == ref or sysname not in by_name:
                    continue
                row = {"system": sysname, "reference": ref}
                for key in ["degradation", "fc_starts", "h2_kg", "cost_usd", "co2_kg", "grid_kwh"]:
                    a, b = float(by_name[sysname].get(key, 0.0)), float(by_name[ref].get(key, 0.0))
                    row[key + "_pct_vs_ref"] = 100.0 * (a - b) / b if abs(b) > 1e-12 else float("nan")
                side_rows.append(row)
    write_csv(RESULTS_DIR / "adaptive_side_cost.csv", side_rows)
    for r in side_rows:
        print(f"[side-cost] {r['system']} vs {r['reference']}: degradation {r['degradation_pct_vs_ref']:+.1f}%  "
              f"FC starts {r['fc_starts_pct_vs_ref']:+.1f}%  H2 {r['h2_kg_pct_vs_ref']:+.1f}%", flush=True)

    print("=== Cross-cycle generalization (all eval cycles) ===", flush=True)
    gen_rows = []
    cfg_dqn = dict(params["dqn"])
    full_env0 = FCEVEnvironment(params, cycle_name=base_cycle, seed=0, context_mode="full")
    veh_env0 = FCEVEnvironment(params, cycle_name=base_cycle, seed=0, context_mode="vehicle")
    for seed in seeds:
        adaptive_agent = DQNAgent.load(
            MODELS_DIR / f"adaptive_dqn_seed{seed}.npz",
            full_env0.state_dim, full_env0.n_actions, cfg_dqn, seed=seed,
        )
        proposed = proposed_agents[seed]
        for cycle_name in eval_cycles:
            env_eval = FCEVEnvironment(params, cycle_name=cycle_name, seed=0, context_mode="full")
            s_adapt, _, _ = eval_named(params, "Adaptive DQN", env_eval, adaptive_agent, w0, True)
            gen_rows.append({"seed": seed, "cycle": cycle_name, "name": "Adaptive DQN", **s_adapt})
            env_eval2 = FCEVEnvironment(params, cycle_name=cycle_name, seed=0, context_mode="full")
            s_prop, _, _ = eval_named(params, "Proposed framework", env_eval2, proposed, knee_w, True)
            gen_rows.append({"seed": seed, "cycle": cycle_name, "name": "Proposed framework", **s_prop})
    write_csv(RESULTS_DIR / "generalization_per_seed.csv", _agg_seed_rows(gen_rows))
    write_csv(RESULTS_DIR / "generalization_summary.csv", _cross_seed_stats(gen_rows))

    print("=== Hydrogen supply-chain design ===", flush=True)
    mc_cfg = params["monte_carlo"]
    n_mc = int(mc_cfg["n_scenarios"])
    thr = float(mc_cfg["success_threshold"])
    p_target = float(mc_cfg.get("success_probability_target", 0.95))
    val_seed = int(mc_cfg.get("validation_seed", 99))
    mean_sc = {"renewable_generation": 110.0, "demand": 8.0, "resilience_penalty": 80.0}

    # (a) nominal designs: GA tuned to ONE mean scenario (what the previous version did)
    ga = SupplyChainGA(params, params["ga"], seed=5)
    x_nom, _, info_nom = ga.optimize(mean_sc)
    ga_cheap = SupplyChainGA(params, params["ga"], seed=6)
    x_nr, _, info_nr = ga_cheap.optimize({"renewable_generation": 110.0, "demand": 8.0, "resilience_penalty": 1.0})
    # (b) robust design: chance-constrained GA over sampled disruption scenarios (independent of validation set)
    best_x, rob_info = design_robust_supply_chain(params, seed=5)
    print("Robust design:", rob_info, flush=True)
    _t, info = evaluate_chromosome(best_x, mean_sc, params)
    info["configuration"] = _config_label(best_x)
    save_supply_results([info, info_nom, info_nr], RESULTS_DIR / "supply_chain_results.csv")

    print("=== Monte Carlo (out-of-sample validation) ===", flush=True)
    designs = [("Robust (chance-constrained)", best_x, "monte_carlo_results.csv"),
               ("Nominal (resilience penalty)", x_nom, "monte_carlo_nominal_design.csv"),
               ("Nominal (cost only)", x_nr, "monte_carlo_no_resilience.csv")]
    mc_summaries, mc_break, mc_store = [], [], {}
    for dname, dx, fname in designs:
        res_d, p_d = run_monte_carlo(params, params["ga"], n_mc, threshold=thr, seed=val_seed, fixed_x=dx)
        save_mc(res_d, RESULTS_DIR / fname)
        sm = summarize_mc(res_d, thr, p_target, dname)
        sm["configuration"] = _config_label(dx)
        mc_summaries.append(sm)
        mc_break.extend(event_breakdown(res_d, dname))
        mc_store[dname] = (res_d, p_d)
        print(f"P(sat>={thr:.2f}) {dname:30s} = {p_d:.4f}  (95% CI {sm['ci95_low']:.4f}-{sm['ci95_high']:.4f})", flush=True)
    write_csv(RESULTS_DIR / "monte_carlo_design_comparison.csv", mc_summaries)
    write_csv(RESULTS_DIR / "monte_carlo_breakdown.csv", mc_break)
    mc_res, p_s = mc_store["Robust (chance-constrained)"]
    mc0, p0 = mc_store["Nominal (cost only)"]
    p_nom = mc_store["Nominal (resilience penalty)"][1]
    if p_s < p_target:
        print(f"WARNING: validated P(success)={p_s:.3f} < target {p_target}. Raise ga.q_store_max, "
              f"monte_carlo.design_margin or design_train_scenarios.", flush=True)

    print("=== Renewable availability sensitivity ===", flush=True)
    ren_levels = [float(x) for x in exp["renewable_levels"]]
    ren_rows = []
    for lvl in ren_levels:
        sc_res, p_lvl = run_monte_carlo(
            params, params["ga"], n_mc, threshold=thr, seed=99,
            ga=None, fixed_x=best_x, re_scaling=lvl,
        )
        ren_rows.append(
            {
                "renewable_level": lvl,
                "success_probability": p_lvl,
                "mean_shortage": float(np.mean([r["shortage"] for r in sc_res])),
                "mean_h2_cost": float(np.mean([r["h2_cost"] for r in sc_res])),
                "mean_co2": float(np.mean([r["co2_kg"] for r in sc_res])),
                "mean_unmet_demand": float(np.mean([r["shortage"] for r in sc_res])),
                "mean_total_cost": float(np.mean([r["total_cost"] for r in sc_res])),
            }
        )
    write_csv(RESULTS_DIR / "renewable_sensitivity.csv", ren_rows)

    print("=== Hydrogen storage sensitivity (MC success) ===", flush=True)
    store_levels = [0.5, 1.0, 1.5, 2.0, 3.0, 5.0]
    store_rows = []
    for sl in store_levels:
        sc_res, p_sl = run_monte_carlo(
            params, params["ga"], n_mc, threshold=thr, seed=99,
            ga=None, fixed_x=best_x, storage_scaling=sl,
        )
        store_rows.append(
            {
                "storage_scaling": sl,
                "success_probability": p_sl,
                "mean_shortage": float(np.mean([r["shortage"] for r in sc_res])),
                "mean_h2_cost": float(np.mean([r["h2_cost"] for r in sc_res])),
                "mean_co2": float(np.mean([r["co2_kg"] for r in sc_res])),
                "mean_total_cost": float(np.mean([r["total_cost"] for r in sc_res])),
            }
        )
    write_csv(RESULTS_DIR / "storage_sensitivity.csv", store_rows)

    print("=== Combined worst-case stress scenarios (EMS level) ===", flush=True)
    proposed_avg = {r["name"]: r for r in _cross_seed_stats(
        [x for x in results["per_seed"] if x["name"] == "Proposed framework"]
    )}
    std_avg = {r["name"]: r for r in _cross_seed_stats(
        [x for x in results["per_seed"] if x["name"] == "Standard DQN"]
    )}
    stress_rows = []
    scenarios = [
        ("Normal", {"re_scale": 1.0, "h2_scale": 1.0, "dem_scale": 1.0, "store_scale": 1.0}),
        ("Renewable shortage", {"re_scale": 0.5, "h2_scale": 1.0, "dem_scale": 1.0, "store_scale": 1.0}),
        ("H2 shortage", {"re_scale": 1.0, "h2_scale": 0.55, "dem_scale": 1.0, "store_scale": 1.0}),
        ("Demand surge", {"re_scale": 1.0, "h2_scale": 1.0, "dem_scale": 1.6, "store_scale": 1.0}),
        ("Compound stress", {"re_scale": 0.5, "h2_scale": 0.55, "dem_scale": 1.6, "store_scale": 0.5}),
    ]
    props = {}
    for seed in seeds:
        if seed in proposed_agents:
            props[seed] = proposed_agents[seed]
        else:
            props[seed] = DQNAgent.load(
                MODELS_DIR / f"{proposed_tag}_seed{seed}.npz",
                full_env0.state_dim, full_env0.n_actions, cfg_dqn, seed=seed,
            )
    for tag, sc in scenarios:
        for seed in seeds:
            for name_key, actor, w_eval, adaptive_flag, seg_mode in [
                ("Standard DQN", None, w0, False, "vehicle"),
                ("Proposed framework", props[seed], knee_w, True, "full"),
            ]:
                envs = FCEVEnvironment(params, cycle_name="US06", seed=3, context_mode=seg_mode)
                envs.p_re = envs.p_re * sc["re_scale"]
                envs.p_solar = envs.p_solar * sc["re_scale"]
                envs.h2_price = envs.h2_price * (0.7 + 0.6 * sc["h2_scale"])
                envs.station_demand = envs.station_demand * sc["dem_scale"]
                envs.h_store_max = envs.h_store_max * sc["store_scale"]
                if name_key == "Standard DQN":
                    st_agent = DQNAgent.load(
                        MODELS_DIR / f"standard_dqn_seed{seed}.npz",
                        veh_env0.state_dim, veh_env0.n_actions, cfg_dqn, seed=seed,
                    )
                    actor = st_agent
                    w_eval = w0
                s, _, _ = eval_named(params, name_key, envs, actor, w_eval, adaptive_flag)
                stress_rows.append(
                    {
                        "scenario": tag,
                        "seed": seed,
                        "name": name_key,
                        "h2_kg": s["h2_kg"],
                        "cost_usd": s["cost_usd"],
                        "co2_kg": s["co2_kg"],
                        "risk": s["risk"],
                        "p_unmet_kwh": s["p_unmet_kwh"],
                        "h_shortage_kg": s["h_shortage_kg"],
                        "final_soc": s["final_soc"],
                        "h_store": float(envs.h_store),
                    }
                )
    stress_summary = _agg_seed_rows(stress_rows)
    write_csv(RESULTS_DIR / "stress_scenarios_per_seed.csv", stress_summary)

    stress_by_scen = {}
    for r in stress_rows:
        key = (r["scenario"], r["name"])
        stress_by_scen.setdefault(key, []).append(r)
    stress_agg = []
    for (scen, name), rs in sorted(stress_by_scen.items()):
        row = {"scenario": scen, "name": name, "n_seeds": len(rs)}
        for k in ("h2_kg", "cost_usd", "co2_kg", "risk", "p_unmet_kwh", "h_shortage_kg"):
            vals = [float(r[k]) for r in rs]
            row[k] = float(np.mean(vals))
            row[k + "_std"] = float(np.std(vals))
        stress_agg.append(row)
    write_csv(RESULTS_DIR / "stress_scenarios_summary.csv", stress_agg)

    print("=== Step 6: close the loop (supply-chain GA -> new H2 conditions -> DQN) ===", flush=True)
    price_base = float(params["hydrogen"]["price_base_usd_per_kg"])
    _lb_total, lb_info = evaluate_chromosome(best_x, mean_sc, params)
    unit_price = float(lb_info["h2_cost"]) / max(lb_info["production"], 1e-6)
    price_factor = unit_price / max(price_base, 1e-6)
    closed_rows = []
    for seed in seeds:
        lim_st = DQNAgent.load(
            MODELS_DIR / f"standard_dqn_seed{seed}.npz",
            veh_env0.state_dim, veh_env0.n_actions, cfg_dqn, seed=seed,
        )
        lim_prop = proposed_agents[seed]
        for loop_name, actor, w_loop, adap, cmode in [
            ("Standard DQN", lim_st, w0, False, "vehicle"),
            ("Proposed framework", lim_prop, knee_w, True, "full"),
        ]:
            env_cl = FCEVEnvironment(params, cycle_name="US06", seed=3, context_mode=cmode)
            env_cl.h2_price = env_cl.h2_price * price_factor
            env_cl.h_store_max = env_cl.h_store_max * 0.5
            s_cl, _, _ = eval_named(params, loop_name, env_cl, actor, w_loop, adap)
            closed_rows.append({
                "name": loop_name,
                "seed": seed,
                "price_factor": price_factor,
                "h2_kg": s_cl["h2_kg"],
                "cost_usd": s_cl["cost_usd"],
                "co2_kg": s_cl["co2_kg"],
                "risk": s_cl["risk"],
                "p_unmet_kwh": s_cl["p_unmet_kwh"],
                "h_shortage_kg": s_cl["h_shortage_kg"],
                "final_soc": s_cl["final_soc"],
            })
    write_csv(RESULTS_DIR / "closed_loop_summary.csv", _agg_seed_rows(closed_rows))

    print("=== Figures ===", flush=True)
    import csv as _csv
    first_seed = seeds[0]
    plots.fig_architecture(FIGURES_DIR / "fig1_architecture.png")
    trait_path = RESULTS_DIR / "train_logs" / f"dqn_adaptive_dqn_seed{first_seed}.csv"
    if trait_path.exists():
        with open(trait_path, newline="", encoding="utf-8") as f:
            adp_rows = list(_csv.DictReader(f))
        plots.fig_dqn_training(adp_rows, FIGURES_DIR / "fig2_dqn_training.png")

    props_trace = proposed_summaries[first_seed][1] if seeds else None
    if props_trace is not None:
        plots.fig_power_split(props_trace, FIGURES_DIR / "fig3_power_split.png")
        plots.fig_soc(props_trace, FIGURES_DIR / "fig4_soc.png")

    plots.fig_pareto(pareto, FIGURES_DIR / "fig7_pareto.png")
    plots.fig_tradeoff(pareto, FIGURES_DIR / "fig8_tradeoff.png")
    plots.fig_ga_config(info, FIGURES_DIR / "fig9_ga_supply.png")
    plots.fig_mc_hist(mc_res, FIGURES_DIR / "fig10_monte_carlo.png", threshold=thr, compare=mc0)

    plots.fig_stress_comparison(stress_agg, FIGURES_DIR / "fig12_stress_scenarios.png")
    plots.fig_renewable_sensitivity(ren_rows, FIGURES_DIR / "fig13_renewable_sensitivity.png")
    plots.fig_storage_sensitivity(store_rows, FIGURES_DIR / "fig15_storage_sensitivity.png")
    plots.fig_closed_loop(_cross_seed_stats(closed_rows), FIGURES_DIR / "fig16_closed_loop.png")
    plots.fig_progression(_cross_seed_stats(results["per_seed"]), FIGURES_DIR / "fig14_progression.png")
    plots.fig_k_sweep(
        sweep_rows, std_base["h2_kg"], std_base["p_unmet_kwh"],
        FIGURES_DIR / "fig17_reserve_k_sweep.png",
    )

    perf_keys = ["Rule-based EMS", "MILP-style", "Standard DQN", "Proposed framework"]
    perf_map = {}
    for r in _cross_seed_stats(results["per_seed"]):
        for k in perf_keys:
            if r["name"] == k:
                perf_map[k] = r
    plots.fig_framework_compare(perf_map, FIGURES_DIR / "fig11_framework.png")

    total_viol = {
        "fc_ramp_violations": int(sum(r["fc_ramp_violations"] for r in results["violations"])),
        "power_balance_errors": int(sum(r["power_balance_errors"] for r in results["violations"])),
        "soc_violations": int(sum(r["soc_violations"] for r in results["violations"])),
    }
    print("TOTAL CONSTRAINT VIOLATIONS", total_viol, flush=True)

    report = {
        "elapsed_s": time.time() - t0,
        "seeds": seeds,
        "episodes": episodes,
        "cycle": base_cycle,
        "eval_cycles": eval_cycles,
        "knee_weights": knee_w,
        "p_success_resilience": p_s,
        "p_success_no_resilience": p0,
        "p_success_nominal_design": p_nom,
        "p_success_target": p_target,
        "mc_design_comparison": mc_summaries,
        "robust_design": rob_info,
        "renewable_sensitivity": ren_rows,
        "storage_sensitivity": store_rows,
        "closed_loop": _cross_seed_stats(closed_rows),
        "constraint_violations": total_viol,
        "progression_summary": _cross_seed_stats(results["per_seed"]),
        "stress_summary": stress_agg,
        "reserve_k_sweep": sweep_rows,
        "k_selected": best_k,
        "soc_base": rsv["soc_base"],
        "risk_blend_alpha": rsv["risk_blend_alpha"],
        "std_compound_baseline": std_base,
        "legacy_reference": legacy_rows,
        "pareto_size": len(pareto),
        "pareto_unmet_range": [min(pv_unmet), max(pv_unmet)],
        "pareto_hshort_range": [min(pv_hshort), max(pv_hshort)],
        "pareto_size_no_resilience": len(pareto0),
        "nsga2_diagnostics": nsga.diagnostics,
    }
    with open(RESULTS_DIR / "summary.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=float)
    print("DONE in %.1fs" % report["elapsed_s"], flush=True)
    for r in _cross_seed_stats(results["per_seed"]):
        print(
            f"{r['name']:24s} H2={r['h2_kg']:.4f}+-{r.get('h2_kg_std',0):.4f} "
            f"cost={r['cost_usd']:.3f} CO2={r['co2_kg']:.3f} "
            f"loss={r['energy_loss_kwh']:.3f} P_unmet={r.get('p_unmet_kwh',0):.5f} "
            f"SOC={r['final_soc']:.3f}",
            flush=True,
        )
    print("TOTAL CONSTRAINT VIOLATIONS", total_viol, flush=True)
    return report


if __name__ == "__main__":
    main()