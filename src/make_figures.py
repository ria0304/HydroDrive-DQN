#!/usr/bin/env python3
"""Rebuild each paper figure as a full A4 page (PNG + PDF). No frontend."""

import csv
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.params import FIGURES_DIR, RESULTS_DIR, ensure_dirs
from src import plots


def _csv(name):
    path = RESULTS_DIR / name
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _num(rows):
    out = []
    for r in rows:
        d = {}
        for k, v in r.items():
            try:
                d[k] = float(v)
            except (TypeError, ValueError):
                d[k] = v
        out.append(d)
    return out


def _read_json_or_none(name):
    path = RESULTS_DIR / name
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return None
    return None


def main():
    ensure_dirs()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    jobs = []

    train_path = RESULTS_DIR / "train_logs" / "dqn_adaptive_dqn_seed42.csv"
    if not train_path.exists():
        train_path = RESULTS_DIR / "dqn_training.csv"
    if train_path.exists():
        train = _num(_csv(str(train_path.relative_to(RESULTS_DIR))))
        jobs.append((plots.fig_dqn_training, (train, FIGURES_DIR / "fig2_dqn_training.png")))

    ems_path = RESULTS_DIR / "ems_results.csv"
    if ems_path.exists():
        ems = _num(_csv("ems_results.csv"))
        jobs.append((plots.fig_power_split, (ems, FIGURES_DIR / "fig3_power_split.png")))
        jobs.append((plots.fig_soc, (ems, FIGURES_DIR / "fig4_soc.png")))

    jobs.append((plots.fig_architecture, (FIGURES_DIR / "fig1_architecture.png",)))

    summary = _read_json_or_none("summary.json")
    perf_path = RESULTS_DIR / "performance_summary.csv"
    perf = _csv("performance_summary.csv") if perf_path.exists() else None

    pareto_path = RESULTS_DIR / "pareto_front.csv"
    pareto = _num(_csv("pareto_front.csv")) if pareto_path.exists() else []
    if pareto:
        jobs.append((plots.fig_pareto, (pareto, FIGURES_DIR / "fig7_pareto.png")))
        jobs.append((plots.fig_tradeoff, (pareto, FIGURES_DIR / "fig8_tradeoff.png")))

    if perf:
        metrics = _num(perf)
        name_map = {r["name"]: r for r in metrics}
        h2_map = {
            k: v for k, v in name_map.items()
            if k in ["Rule-based EMS", "Standard DQN", "Adaptive DQN", "Proposed framework"]
        }
        if h2_map:
            jobs.append((plots.fig_h2_bar, (h2_map, FIGURES_DIR / "fig5_h2_comparison.png")))
        if "Standard DQN" in name_map and "Proposed framework" in name_map:
            jobs.append((
                plots.fig_adaptive_vs_std,
                (name_map["Standard DQN"], name_map["Proposed framework"], FIGURES_DIR / "fig6_adaptive_vs_std.png"),
            ))
        rank_names = ["Rule-based EMS", "MILP-style", "Standard DQN", "DQN + H2",
                      "DQN + H2 + Renewables", "Adaptive DQN", "Proposed framework"]
        subset = {}
        for n in rank_names:
            if n in name_map:
                subset[n] = name_map[n]
        if subset:
            jobs.append((plots.fig_progression, (metrics, FIGURES_DIR / "fig14_progression.png")))

    supply_path = RESULTS_DIR / "supply_chain_results.csv"
    if supply_path.exists():
        supply = _csv("supply_chain_results.csv")
        info = dict(supply[0])
        for k in ["shortage", "production_cost", "transport_cost", "storage_cost"]:
            try:
                info[k] = float(info[k])
            except (TypeError, ValueError):
                pass
        jobs.append((plots.fig_ga_config, (info, FIGURES_DIR / "fig9_ga_supply.png")))

    mc_path = RESULTS_DIR / "monte_carlo_results.csv"
    if mc_path.exists():
        mc = _num(_csv("monte_carlo_results.csv"))
        thr = 0.95
        if summary and "monte_carlo" in summary:
            thr = 0.95
        nom_path = RESULTS_DIR / "monte_carlo_no_resilience.csv"
        nom = _num(_csv("monte_carlo_no_resilience.csv")) if nom_path.exists() else None
        jobs.append((plots.fig_mc_hist, (mc, FIGURES_DIR / "fig10_monte_carlo.png", thr, nom)))

    stress_path = RESULTS_DIR / "stress_scenarios_summary.csv"
    if stress_path.exists():
        jobs.append((plots.fig_stress_comparison, (_num(_csv("stress_scenarios_summary.csv")), FIGURES_DIR / "fig12_stress_scenarios.png")))

    ren_path = RESULTS_DIR / "renewable_sensitivity.csv"
    if ren_path.exists():
        jobs.append((plots.fig_renewable_sensitivity, (_num(_csv("renewable_sensitivity.csv")), FIGURES_DIR / "fig13_renewable_sensitivity.png")))

    store_path = RESULTS_DIR / "storage_sensitivity.csv"
    if store_path.exists():
        jobs.append((plots.fig_storage_sensitivity, (_num(_csv("storage_sensitivity.csv")), FIGURES_DIR / "fig15_storage_sensitivity.png")))

    closed_path = RESULTS_DIR / "closed_loop_summary.csv"
    if closed_path.exists():
        jobs.append((plots.fig_closed_loop, (_num(_csv("closed_loop_summary.csv")), FIGURES_DIR / "fig16_closed_loop.png")))

    k_path = RESULTS_DIR / "reserve_k_sweep.csv"
    if k_path.exists():
        k_rows = _num(_csv("reserve_k_sweep.csv"))
        std_h2 = None
        std_unmet = None
        if summary:
            sbl = summary.get("std_compound_baseline") or {}
            std_h2 = sbl.get("h2_kg")
            std_unmet = sbl.get("p_unmet_kwh")
        if std_h2 is None or std_unmet is None:
            std_h2 = max(r.get("h2_kg", 0.0) for r in k_rows)
            std_unmet = max(r.get("p_unmet_kwh", 0.0) for r in k_rows)
        jobs.append((plots.fig_k_sweep, (k_rows, std_h2, std_unmet, FIGURES_DIR / "fig17_reserve_k_sweep.png")))

    if perf and summary:
        table = {
            "MILP-style": name_map["MILP-style"] if "MILP-style" in name_map else {},
            "Rule-based": name_map["Rule-based EMS"] if "Rule-based EMS" in name_map else {},
            "Standard DQN": name_map["Standard DQN"] if "Standard DQN" in name_map else {},
            "Proposed": name_map["Proposed framework"] if "Proposed framework" in name_map else {},
        }
        if all(table.values()):
            jobs.append((plots.fig_framework_compare, (table, FIGURES_DIR / "fig11_framework.png")))

    pdfs = []
    for fn, args in jobs:
        pdf = fn(*args)
        pdfs.append(pdf)
        out_path = next((a for a in args if isinstance(a, Path)), None)
        print("wrote", out_path.stem if out_path is not None else fn.__name__, flush=True)

    if pdfs:
        combined = FIGURES_DIR / "all_figures.pdf"
        try:
            from pypdf import PdfWriter
            w = PdfWriter()
            for p in pdfs:
                w.append(str(p))
            w.write(str(combined))
            w.close()
        except Exception:
            from matplotlib.backends.backend_pdf import PdfPages
            import matplotlib.pyplot as plt
            with PdfPages(combined) as pdf:
                for p in pdfs:
                    fig = plt.figure(figsize=plots.PAGE)
                    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
                    img = plt.imread(p)
                    ax = fig.add_axes([0, 0, 1, 1])
                    ax.imshow(img)
                    ax.axis("off")
                    pdf.savefig(fig, dpi=200)
                    plt.close(fig)
        print("combined", combined, flush=True)


if __name__ == "__main__":
    main()