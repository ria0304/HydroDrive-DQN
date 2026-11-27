"""One figure per full A4 page. No dashboard."""

from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages


PAGE = (11.69, 8.27)
PAGE_PORTRAIT = (8.27, 11.69)

C = {
    "line": "#1f4e79",
    "line2": "#c45911",
    "line3": "#548235",
    "line4": "#7030a0",
    "gray": "#7f7f7f",
    "fill": "#2e75b6",
    "fill2": "#ed7d31",
    "fill3": "#70ad47",
    "fill4": "#9e480e",
    "red": "#c00000",
    "grid": "#d9d9d9",
    "text": "#1a1a1a",
}


def _style():
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#333333",
            "axes.labelcolor": C["text"],
            "text.color": C["text"],
            "xtick.color": C["text"],
            "ytick.color": C["text"],
            "grid.color": C["grid"],
            "grid.linestyle": "-",
            "grid.linewidth": 0.6,
            "legend.facecolor": "white",
            "legend.edgecolor": "#cccccc",
            "font.size": 13,
            "axes.titlesize": 18,
            "axes.titleweight": "bold",
            "axes.labelsize": 14,
            "figure.titlesize": 18,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def _page(portrait=False):
    _style()
    size = PAGE_PORTRAIT if portrait else PAGE
    fig, ax = plt.subplots(figsize=size)
    fig.subplots_adjust(left=0.10, right=0.96, top=0.88, bottom=0.12)
    return fig, ax


def fig_storage_sensitivity(store_rows, path):
    """Success probability vs hydrogen-storage scaling factor."""
    fig, ax = _page()
    x = [float(r["storage_scaling"]) for r in store_rows]
    y = [float(r["success_probability"]) * 100 for r in store_rows]
    ax.plot(x, y, color=C["line2"], lw=2.4, marker="s", ms=8, label="Resilience-aware config")
    ax.axhline(95.0, color=C["red"], ls="--", lw=1.6, label="95% target")
    ax.set_xlabel("Hydrogen storage capacity factor")
    ax.set_ylabel("Demand-satisfaction probability (%)")
    ax.set_title("Figure 15. Success probability vs hydrogen storage capacity")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.7)
    ax.legend(loc="lower right")
    ax.set_xticks(x)
    return _save(fig, path)


def fig_closed_loop(closed_rows, path):
    """Closed-loop feedback: cost/risk of Standard DQN vs Proposed framework
    when the supply-chain GA's updated H2 price and storage feed back to the DQN."""
    fig, ax = _page()
    names = []
    cost = []
    risk = []
    for r in closed_rows:
        if r.get("name") not in names:
            names.append(r["name"])
            cost.append(float(r.get("cost_usd", 0.0)))
            risk.append(float(r.get("risk", 0.0)))
    x = np.arange(len(names))
    w = 0.36
    ax.bar(x - w / 2, cost, w, color=C["fill"], edgecolor="#333333", label="Cost (USD)")
    ax2 = ax.twinx()
    ax2.bar(x + w / 2, risk, w, color=C["fill3"], edgecolor="#333333", label="Risk")
    ax.set_xticks(x, names)
    ax.set_ylabel("Cost (USD)")
    ax2.set_ylabel("Risk")
    ax.set_title("Figure 16. Closed-loop evaluation under updated H2 conditions")
    ax.grid(True, axis="y", alpha=0.7)
    return _save(fig, path)


def _save(fig, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    pdf_path = path.with_suffix(".pdf")
    fig.savefig(pdf_path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return pdf_path


def fig_architecture(path):
    _style()
    fig, ax = plt.subplots(figsize=PAGE_PORTRAIT)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 16)
    ax.axis("off")
    ax.set_title("Figure 1. Proposed architecture", pad=18)

    boxes = [
        (1.5, 14.4, 7.0, 1.1, "Renewable + Demand Data", C["fill"]),
        (1.5, 12.7, 7.0, 1.1, "Monte Carlo Scenarios", C["line4"]),
        (1.0, 10.2, 8.0, 1.9, "NSGA-II\nCost  |  CO2  |  Energy Loss  |  Resilience", C["fill2"]),
        (1.5, 8.6, 7.0, 1.0, "Optimal system parameters", C["gray"]),
        (1.0, 6.2, 8.0, 1.9, "Adaptive DQN\nVehicle state + H2 avail/cost + RE + Demand", C["fill"]),
        (1.5, 4.7, 7.0, 1.0, "Fuel-cell / Battery Power Allocation", C["fill3"]),
        (1.0, 2.8, 8.0, 1.4, "Hydrogen GA   Production / Storage / Transport", C["fill4"]),
        (1.5, 1.2, 7.0, 1.1, "Updated H2 conditions  ->  Feedback", C["line"]),
    ]
    for x, y, w, h, label, color in boxes:
        rect = plt.Rectangle((x, y), w, h, fill=True, facecolor="#f7f9fc", edgecolor=color, lw=2.2, zorder=2)
        ax.add_patch(rect)
        ax.text(x + w / 2, y + h / 2, label, ha="center", va="center", color=C["text"], fontsize=12, zorder=3)

    for y0, y1 in [(14.4, 13.8), (12.7, 12.1), (10.2, 9.6), (8.6, 8.1), (6.2, 5.7), (4.7, 4.2), (2.8, 2.3)]:
        ax.annotate("", xy=(5, y1 - 0.15), xytext=(5, y0),
                    arrowprops=dict(arrowstyle="-|>", color=C["line"], lw=1.6))
    ax.annotate(
        "",
        xy=(9.3, 7.1),
        xytext=(9.3, 1.75),
        arrowprops=dict(arrowstyle="-|>", color=C["fill2"], lw=1.8, connectionstyle="arc3,rad=0.28"),
    )
    ax.text(9.55, 4.4, "Feedback", rotation=90, va="center", color=C["fill2"], fontsize=12)
    return _save(fig, path)


def fig_dqn_training(rows, path):
    fig, ax = _page()
    ep = [int(r["episode"]) for r in rows]
    rew = [float(r["reward"]) for r in rows]
    ax.plot(ep, rew, color=C["fill"], lw=2.0, marker="o", ms=4.5, label="Episode reward")
    if len(rew) >= 5:
        k = np.convolve(rew, np.ones(5) / 5.0, mode="valid")
        ax.plot(ep[4:], k, color=C["fill2"], lw=2.6, label="5-episode moving average")
    ax.set_xlabel("Episode")
    ax.set_ylabel("Reward")
    ax.set_title("Figure 2. DQN training convergence")
    ax.grid(True, alpha=0.7)
    ax.legend(loc="lower right")
    return _save(fig, path)


def fig_power_split(trace, path):
    fig, ax = _page()
    t = [float(r["time"]) for r in trace]
    ax.plot(t, [float(r["P_demand"]) for r in trace], color=C["gray"], lw=1.4, label="P demand")
    ax.plot(t, [float(r["P_fc"]) for r in trace], color=C["fill"], lw=1.8, label="P fuel cell")
    ax.plot(t, [float(r["P_battery"]) for r in trace], color=C["fill2"], lw=1.6, label="P battery")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Power (kW)")
    ax.set_title("Figure 3. Fuel-cell vs battery power over driving cycle")
    ax.grid(True, alpha=0.7)
    ax.legend(loc="upper right")
    return _save(fig, path)


def fig_soc(trace, path):
    fig, ax = _page()
    ax.plot([float(r["time"]) for r in trace], [float(r["SOC"]) for r in trace], color=C["line"], lw=2.2)
    ax.axhline(0.20, color=C["red"], ls="--", lw=1.4, label="SOC min")
    ax.axhline(0.90, color=C["fill3"], ls="--", lw=1.4, label="SOC max")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Battery SOC")
    ax.set_ylim(0.0, 1.0)
    ax.set_title("Figure 4. SOC trajectory")
    ax.grid(True, alpha=0.7)
    ax.legend(loc="best")
    return _save(fig, path)


def fig_h2_bar(metrics_by_name, path):
    fig, ax = _page()
    names = list(metrics_by_name.keys())
    vals = [float(metrics_by_name[n]["h2_kg"]) for n in names]
    colors = [C["gray"], C["fill"], C["fill2"], C["fill3"]]
    bars = ax.bar(names, vals, color=colors[: len(names)], edgecolor="#333333", width=0.62)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=12)
    ax.set_ylabel("Hydrogen consumption (kg)")
    ax.set_title("Figure 5. Hydrogen consumption comparison")
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_ylim(0, max(vals) * 1.18)
    return _save(fig, path)


def fig_adaptive_vs_std(metrics_a, metrics_b, path, labels=("Standard DQN", "Proposed framework")):
    fig, ax = _page()
    keys = ["h2_kg", "cost_usd", "energy_loss_kwh", "degradation", "co2_kg"]
    nice = ["H2 (kg)", "Cost (USD)", "Energy loss", "Degradation", "CO2 (kg)"]
    x = np.arange(len(keys))
    va = np.array([float(metrics_a[k]) for k in keys], dtype=float)
    vb = np.array([float(metrics_b[k]) for k in keys], dtype=float)
    scale = np.maximum(np.maximum(va, vb), 1e-9)
    ax.bar(x - 0.18, va / scale, 0.36, color=C["fill"], edgecolor="#333333", label=labels[0])
    ax.bar(x + 0.18, vb / scale, 0.36, color=C["fill3"], edgecolor="#333333", label=labels[1])
    ax.set_xticks(x, nice)
    ax.set_ylabel("Normalized value (column max = 1)")
    ax.set_title("Figure 6. Adaptive DQN vs standard DQN")
    ax.legend()
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_ylim(0, 1.15)
    return _save(fig, path)


def fig_pareto(pareto, path):
    _style()
    fig = plt.figure(figsize=PAGE)
    ax = fig.add_subplot(111, projection="3d")
    fig.subplots_adjust(left=0.04, right=0.92, top=0.88, bottom=0.06)
    c = [float(p["H2_cost"]) for p in pareto]
    y = [float(p["CO2"]) for p in pareto]
    z = [float(p["energy_loss"]) for p in pareto]
    r = [float(p["P_unmet"]) for p in pareto]
    sc = ax.scatter(c, y, z, c=r, cmap="viridis", s=70, edgecolors="k", linewidths=0.3)
    ax.set_xlabel("H2 cost")
    ax.set_ylabel("CO2")
    ax.set_zlabel("Energy loss")
    ax.set_title("Figure 7. NSGA-II Pareto front")
    cb = fig.colorbar(sc, ax=ax, pad=0.08, shrink=0.72)
    cb.set_label("Power shortage P_unmet (kWh)")
    return _save(fig, path)


def fig_tradeoff(pareto, path):
    fig, ax = _page()
    x = [float(p["H2_cost"]) for p in pareto]
    y = [float(p["CO2"]) for p in pareto]
    s = [40 + 1200 * float(p["H_shortage"]) for p in pareto]
    sc = ax.scatter(
        x, y, s=s, c=[float(p["energy_loss"]) for p in pareto],
        cmap="coolwarm", edgecolors="#333333", linewidths=0.5
    )
    cb = fig.colorbar(sc, ax=ax, pad=0.02)
    cb.set_label("Energy loss")
    ax.set_xlabel("Hydrogen cost")
    ax.set_ylabel("CO2")
    ax.set_title("Figure 8. Cost-CO2-shortage trade-off (marker size = H2 shortage)")
    ax.grid(True, alpha=0.7)
    return _save(fig, path)


def fig_ga_config(info, path):
    fig, ax = _page()
    labels = ["Production", "Transport", "Storage", "Shortage"]
    vals = [
        float(info["production_cost"]),
        float(info["transport_cost"]),
        float(info["storage_cost"]),
        float(info["shortage"]) * 18.0,
    ]
    bars = ax.bar(labels, vals, color=[C["fill3"], C["fill"], C["fill2"], C["red"]], edgecolor="#333333", width=0.6)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + max(vals) * 0.02, f"{v:.2f}", ha="center", fontsize=12)
    ax.set_ylabel("Cost")
    cfg = info.get("configuration", "")
    ax.set_title(f"Figure 9. GA supply-chain configuration  {cfg}")
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_ylim(0, max(vals) * 1.18 if max(vals) > 0 else 1)
    return _save(fig, path)


def fig_mc_hist(results, path, threshold=0.95, compare=None,
                labels=("Robust design", "Nominal design")):
    fig, ax = _page()
    sat = [float(r["demand_satisfaction"]) for r in results]
    p1 = float(np.mean([float(x) >= threshold for x in sat]))
    bins = np.linspace(0.0, 1.0, 41)
    if compare is not None:
        sat2 = [float(r["demand_satisfaction"]) for r in compare]
        p2 = float(np.mean([float(x) >= threshold for x in sat2]))
        ax.hist(sat2, bins=bins, color=C["fill2"], alpha=0.65, edgecolor="white", linewidth=0.4,
                label=f"{labels[1]}  (P success = {p2:.1%})")
    ax.hist(sat, bins=bins, color=C["fill"], alpha=0.85, edgecolor="white", linewidth=0.4,
            label=f"{labels[0]}  (P success = {p1:.1%})")
    ax.axvline(threshold, color=C["red"], ls="--", lw=2.0, label=f"Success criterion: satisfaction >= {threshold:.0%}")
    ax.set_xlabel("Demand satisfaction = min(1, available H2 / demand)")
    ax.set_ylabel("Number of scenarios")
    ax.set_title("Figure 10. Monte Carlo demand-satisfaction distribution (out-of-sample)")
    ax.legend(loc="upper left")
    ax.grid(True, axis="y", alpha=0.7)
    return _save(fig, path)


def fig_framework_compare(table, path):
    fig, ax = _page()
    names = list(table.keys())
    cost = [float(table[n]["cost_usd"]) for n in names]
    co2 = [float(table[n]["co2_kg"]) for n in names]
    x = np.arange(len(names))
    w = 0.36
    b1 = ax.bar(x - w / 2, cost, w, color=C["fill2"], edgecolor="#333333", label="Cost (USD)")
    ax2 = ax.twinx()
    b2 = ax2.bar(x + w / 2, co2, w, color=C["fill"], edgecolor="#333333", label="CO2 (kg)")
    ax.set_xticks(x, names)
    ax.set_ylabel("Cost (USD)")
    ax2.set_ylabel("CO2 (kg)")
    ax.set_title("Figure 11. MILP vs conventional vs proposed framework")
    ax.grid(True, axis="y", alpha=0.7)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper right")
    return _save(fig, path)


def fig_stress_comparison(stress_agg, path):
    """Grouped bars: Standard DQN vs Proposed across stress scenarios."""
    fig, ax = _page()
    scen_order = ["Normal", "Renewable shortage", "H2 shortage", "Demand surge", "Compound stress"]
    scen_names = sorted({r["scenario"] for r in stress_agg}, key=lambda s: scen_order.index(s) if s in scen_order else 99)
    std = {r["scenario"]: r for r in stress_agg if r["name"] == "Standard DQN"}
    prop = {r["scenario"]: r for r in stress_agg if r["name"] == "Proposed framework"}
    x = np.arange(len(scen_names))
    w = 0.36
    vals_std = [std.get(s, {}).get("h2_kg", 0.0) for s in scen_names]
    vals_prop = [prop.get(s, {}).get("h2_kg", 0.0) for s in scen_names]
    std_err = [std.get(s, {}).get("h2_kg_std", 0.0) for s in scen_names]
    prop_err = [prop.get(s, {}).get("h2_kg_std", 0.0) for s in scen_names]
    ax.bar(x - w / 2, vals_std, w, yerr=std_err, capsize=4, color=C["fill"], edgecolor="#333333", label="Standard DQN")
    ax.bar(x + w / 2, vals_prop, w, yerr=prop_err, capsize=4, color=C["fill3"], edgecolor="#333333", label="Proposed framework")
    ax.set_xticks(x, scen_names)
    ax.set_ylabel("Hydrogen consumption (kg)")
    ax.set_title("Figure 12. Performance under stress scenarios (mean +/- std over seeds)")
    ax.legend(loc="upper left")
    ax.grid(True, axis="y", alpha=0.7)
    return _save(fig, path)


def fig_renewable_sensitivity(ren_rows, path):
    """Success probability vs renewable availability level."""
    fig, ax = _page()
    x = [float(r["renewable_level"]) for r in ren_rows]
    y = [float(r["success_probability"]) * 100 for r in ren_rows]
    ax.plot(x, y, color=C["line"], lw=2.4, marker="o", ms=8, label="Resilience-aware config")
    ax.axhline(95.0, color=C["red"], ls="--", lw=1.6, label="95% target")
    ax.set_xlabel("Renewable availability factor")
    ax.set_ylabel("Demand-satisfaction probability (%)")
    ax.set_title("Figure 13. Success probability vs renewable availability")
    ax.set_ylim(0, 105)
    ax.grid(True, alpha=0.7)
    ax.legend(loc="lower right")
    ax.set_xticks(x)
    return _save(fig, path)


def fig_progression(summary, path):
    """Step-by-step model progression with error bars: H2 + cost."""
    fig, ax = _page()
    order = ["Rule-based EMS", "MILP-style", "Standard DQN", "DQN + H2", "DQN + H2 + Renewables",
             "Adaptive DQN", "Proposed framework"]
    name_map = {r["name"]: r for r in summary}
    present = [n for n in order if n in name_map]
    x = np.arange(len(present))
    h2 = [name_map[n]["h2_kg"] for n in present]
    h2_err = [name_map[n].get("h2_kg_std", 0.0) for n in present]
    color_seq = [C["gray"], C["fill2"], C["fill"], C["line"], C["line2"], C["line3"], C["fill3"]]
    ax.bar(x, h2, yerr=h2_err, capsize=4, color=color_seq[: len(present)], edgecolor="#333333", width=0.62)
    for i, (xx, v) in enumerate(zip(x, h2)):
        ax.text(xx, v + (max(h2) * 0.02), f"{v:.3f}", ha="center", va="bottom", fontsize=11)
    ax.set_xticks(x, [n.replace("\n", " ") for n in present], rotation=20, ha="right")
    ax.set_ylabel("Hydrogen consumption (kg)")
    ax.set_title("Figure 14. Model progression (matched multi-seed protocol)")
    ax.grid(True, axis="y", alpha=0.7)
    ax.set_ylim(0, max(h2) * 1.3 if max(h2) > 0 else 1)
    return _save(fig, path)


def fig_k_sweep(sweep_rows, std_h2, std_unmet, path):
    """Reserve-strength k sweep: H2 vs P_unmet for dynamic SOC reserve, with Standard DQN baseline."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=PAGE)
    fig.subplots_adjust(left=0.09, right=0.97, top=0.85, bottom=0.13, wspace=0.24)
    ks = [float(r["k"]) for r in sweep_rows if r.get("k") is not None]
    h2 = [float(r["h2_kg"]) for r in sweep_rows if r.get("k") is not None]
    un = [float(r["p_unmet_kwh"]) for r in sweep_rows if r.get("k") is not None]
    ax1.plot(ks, h2, color=C["line"], lw=2.4, marker="o", ms=8, label="Dynamic-reserve Proposed (compound stress)")
    ax1.axhline(std_h2, color=C["fill2"], ls="--", lw=1.8, label="Standard DQN baseline")
    ax1.set_xlabel("Reserve strength k")
    ax1.set_ylabel("Hydrogen consumption (kg)")
    ax1.set_title("Figure 17. H2 vs reserve strength")
    ax1.grid(True, alpha=0.7)
    ax1.legend(loc="best")
    ax2.plot(ks, un, color=C["line3"], lw=2.4, marker="s", ms=8, label="P_unmet (kWh)")
    ax2.axhline(std_unmet, color=C["fill2"], ls="--", lw=1.8, label="Standard DQN baseline")
    ax2.set_xlabel("Reserve strength k")
    ax2.set_ylabel("Power shortage P_unmet (kWh)")
    ax2.set_title("Figure 17 (cont). Power reserve vs strength")
    ax2.grid(True, alpha=0.7)
    ax2.legend(loc="best")
    return _save(fig, path)


def write_combined_pdf(pdf_paths, out_path):
    """Stack already-rendered page PDFs into one file with one graph per page."""
    from pypdf import PdfWriter
    w = PdfWriter()
    for p in pdf_paths:
        w.append(str(p))
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    w.write(str(out_path))
    w.close()


def write_combined_pdf_mpl(fig_builders, out_path):
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(out_path) as pdf:
        for build in fig_builders:
            fig = build()
            pdf.savefig(fig, bbox_inches="tight", facecolor="white")
            plt.close(fig)
