#!/usr/bin/env python3
"""Re-run only the downstream stages (NSGA-II, supply-chain design, Monte Carlo, their figures)
without retraining any DQN. Use after editing nsga2 / ga / monte_carlo / stress_eval settings in
data/vehicle_params.json.  Requires a previous full run (results/summary.json etc. are updated in place).

    python src/rerun_opt.py            # full-size
    python src/rerun_opt.py --mc 2000  # quicker Monte Carlo
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.params import load_params, ensure_dirs, RESULTS_DIR, FIGURES_DIR
from src.nsga2 import NSGA2
from src.supply_chain import SupplyChainGA, save_supply_results, evaluate_chromosome, _config_label
from src.monte_carlo import (run_monte_carlo, save_mc, design_robust_supply_chain, summarize_mc, event_breakdown)
from src.io_csv import write_csv
from src import plots
from src.run_all import cheap_eval_stress


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mc", type=int, default=None, help="Monte Carlo scenarios")
    args = ap.parse_args(argv)
    ensure_dirs()
    params = load_params()
    if args.mc:
        params["monte_carlo"]["n_scenarios"] = args.mc

    print("=== NSGA-II (stress-aware, with resilience) ===", flush=True)
    ev = lambda w: cheap_eval_stress(params, w, cycle="US06", seed=2, adaptive=True)
    nsga = NSGA2(ev, params["nsga2"], seed=7, with_resilience=True)
    pareto, knee, hist = nsga.run(log_path=RESULTS_DIR / "pareto_front.csv")
    write_csv(RESULTS_DIR / "nsga2_history.csv", hist)
    write_csv(RESULTS_DIR / "nsga2_diagnostics.csv", nsga.diagnostics)
    print("Knee weights:", knee[0], flush=True)

    print("=== NSGA-II (stress-aware, without resilience weight) ===", flush=True)
    nsga0 = NSGA2(ev, params["nsga2"], seed=8, with_resilience=False)
    pareto0, _, _ = nsga0.run(log_path=RESULTS_DIR / "pareto_front_no_resilience.csv")
    write_csv(RESULTS_DIR / "nsga2_diagnostics_no_resilience.csv", nsga0.diagnostics)

    print("=== Supply-chain design + Monte Carlo ===", flush=True)
    mc_cfg = params["monte_carlo"]
    n_mc = int(mc_cfg["n_scenarios"])
    thr = float(mc_cfg["success_threshold"])
    p_target = float(mc_cfg.get("success_probability_target", 0.95))
    val_seed = int(mc_cfg.get("validation_seed", 99))
    mean_sc = {"renewable_generation": 110.0, "demand": 8.0, "resilience_penalty": 80.0}

    x_nom, _, info_nom = SupplyChainGA(params, params["ga"], seed=5).optimize(mean_sc)
    x_nr, _, info_nr = SupplyChainGA(params, params["ga"], seed=6).optimize(
        {"renewable_generation": 110.0, "demand": 8.0, "resilience_penalty": 1.0})
    best_x, rob_info = design_robust_supply_chain(params, seed=5)
    _t, info = evaluate_chromosome(best_x, mean_sc, params)
    info["configuration"] = _config_label(best_x)
    save_supply_results([info, info_nom, info_nr], RESULTS_DIR / "supply_chain_results.csv")

    designs = [("Robust (chance-constrained)", best_x, "monte_carlo_results.csv"),
               ("Nominal (resilience penalty)", x_nom, "monte_carlo_nominal_design.csv"),
               ("Nominal (cost only)", x_nr, "monte_carlo_no_resilience.csv")]
    summaries, breakdown, store = [], [], {}
    for name, x, fname in designs:
        res, p = run_monte_carlo(params, params["ga"], n_mc, threshold=thr, seed=val_seed, fixed_x=x)
        save_mc(res, RESULTS_DIR / fname)
        sm = summarize_mc(res, thr, p_target, name)
        sm["configuration"] = _config_label(x)
        summaries.append(sm)
        breakdown.extend(event_breakdown(res, name))
        store[name] = (res, p)
        print(f"P(sat>={thr:.2f}) {name:30s} = {p:.4f}  (95% CI {sm['ci95_low']:.4f}-{sm['ci95_high']:.4f})", flush=True)
    write_csv(RESULTS_DIR / "monte_carlo_design_comparison.csv", summaries)
    write_csv(RESULTS_DIR / "monte_carlo_breakdown.csv", breakdown)

    mc_res = store["Robust (chance-constrained)"][0]
    mc0 = store["Nominal (cost only)"][0]
    plots.fig_pareto(pareto, FIGURES_DIR / "fig7_pareto.png")
    plots.fig_tradeoff(pareto, FIGURES_DIR / "fig8_tradeoff.png")
    plots.fig_ga_config(info, FIGURES_DIR / "fig9_ga_supply.png")
    plots.fig_mc_hist(mc_res, FIGURES_DIR / "fig10_monte_carlo.png", threshold=thr, compare=mc0)

    sp = RESULTS_DIR / "summary.json"
    report = json.loads(sp.read_text()) if sp.exists() else {}
    report.update({
        "knee_weights": knee[0],
        "p_success_resilience": store["Robust (chance-constrained)"][1],
        "p_success_nominal_design": store["Nominal (resilience penalty)"][1],
        "p_success_no_resilience": store["Nominal (cost only)"][1],
        "p_success_target": p_target,
        "mc_design_comparison": summaries,
        "robust_design": rob_info,
        "pareto_size": len(pareto),
        "pareto_size_no_resilience": len(pareto0),
        "nsga2_diagnostics": nsga.diagnostics,
    })
    sp.write_text(json.dumps(report, indent=2, default=float), encoding="utf-8")
    print("Done. Run  python src/make_figures.py  to rebuild the combined figure pages.")


if __name__ == "__main__":
    main()
