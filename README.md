<div align="center">

[![GitHub](https://img.shields.io/badge/GitHub-HydroDrive--DQN-black?style=flat-square&logo=github)](https://github.com/ria0304/HydroDrive-DQN)
[![MARC 2027](https://img.shields.io/badge/Accepted-MARC%202027-brightgreen?style=flat-square)](https://marc2027.srhu.edu.in/)
<img src="https://img.shields.io/badge/NumPy-Vectorized%20RL-blue?style=flat-square&logo=numpy" />
<img src="https://img.shields.io/badge/Algorithms-DQN%20%7C%20NSGA--II%20%7C%20GA-purple?style=flat-square" />
<img src="https://img.shields.io/badge/Validation-Monte%20Carlo-orange?style=flat-square" />
<img src="https://img.shields.io/badge/Dashboard-Flask-green?style=flat-square&logo=flask" />

# HydroDrive-DQN — Adaptive FCEV–Hydrogen Co-Optimization

**Drive the vehicle. Plan the supply chain. Close the loop.**

A resilience-aware pipeline that couples fuel-cell EV energy management with hydrogen infrastructure planning — NSGA-II sets system priorities, an adaptive DQN drives the vehicle, a genetic algorithm sizes the supply chain, and Monte Carlo simulation stress-tests the whole thing against demand and renewable uncertainty.

</div>

---

## Publication

This repository accompanies the paper:

> **HydroDrive-DQN: A Deep Reinforcement Learning Framework for Co-Optimizing Fuel-Cell Electric Vehicle Energy Management and Resilient Hydrogen Supply Chains**
> Ria S, Mitakshi Sinha, Vansh Agrawal, Chirag Joshi
> Department of Computer Science and Data Science, Manipal University Jaipur, Jaipur, India

**Accepted at [MARC 2027](https://marc2027.srhu.edu.in/)** · SRHU University, Dehradun · 21–22 January 2027 · Paper ID 280

See [Citation](#citation) for how to cite this work.

---

## The Problem

Fuel-cell EV control and hydrogen infrastructure planning are usually solved in isolation.

**Energy management systems (EMS)** are typically rule-based or trained on vehicle state alone — they don't know whether hydrogen is scarce, expensive, or backed by renewables right now, so they can't adapt.

**Supply-chain design** (production, storage, transport) is optimized separately, against static demand assumptions — so a plan that looks efficient on paper can fail under real renewable and demand variability.

Neither side talks to the other, and neither is validated against uncertainty before it's trusted.

---

## The Solution

HydroDrive-DQN closes the loop between vehicle-level control and system-level planning through one adaptive pipeline:

- **NSGA-II** searches system-level trade-offs — hydrogen cost, CO₂, energy loss, resilience — and hands down reward weights
- **Adaptive DQN** allocates fuel-cell vs battery power per timestep, using vehicle state *plus* live hydrogen availability, hydrogen cost, renewable output, and demand
- **Reward reshaping** shifts those weights dynamically as hydrogen/renewable context changes — the same DQN behaves differently in a hydrogen-scarce scenario vs a renewable-rich one
- **Hydrogen Supply-Chain GA** sizes production, storage, and transport routes against the vehicle-level results
- **Monte Carlo validation** (10,000 out-of-sample scenarios) checks whether the resulting system satisfies demand ≥95% of the time under random renewable, demand **and supply-disruption** draws

The novelty is the **adaptive coupling** between these stages, not any one algorithm in isolation.

---

## Core Pipeline

```
NSGA-II
(system-level weights: H2 cost, CO2, energy loss, resilience)
        ↓
Adaptive DQN
(vehicle state + hydrogen/renewable context → fuel-cell power)
        ↓
Reward reshaping
(weights shift with H2 availability, H2 cost, renewable power, demand)
        ↓
Hydrogen Supply-Chain GA
(production, storage, transport)
        ↓
Monte Carlo validation
(10,000 scenarios → demand-satisfaction probability, success if ≥95%)
        ↓
17 figures + Flask dashboard
```

---

## Features

| Feature | Status |
|---|---|
| Adaptive hydrogen-aware DQN (fuel-cell vs battery allocation) | ✅ |
| Context-driven reward reshaping (H2 availability, H2 cost, renewable, demand) | ✅ |
| NSGA-II system-level trade-off search (cost / CO₂ / loss / resilience) | ✅ |
| Hydrogen supply-chain GA (production / storage / transport) | ✅ |
| Monte Carlo scenario validation (10,000 runs, 95% demand-satisfaction threshold) | ✅ |
| Baselines: rule-based EMS, thermostat EMS, standard DQN, MILP-style myopic | ✅ |
| Ablation studies (DQN+H2, DQN+H2+renewable) | ✅ |
| 4 driving cycles (WLTP, NEDC, US06, UDDS) | ✅ |
| Sensitivity sweeps (renewable, storage, reserve-k) | ✅ |
| Closed-loop re-optimization from trained weights (`rerun_opt.py`) | ✅ |
| 17 auto-generated figures, one per page (PNG + PDF + combined PDF) | ✅ |
| Flask preview dashboard (training curves, Pareto front, Monte Carlo) | ✅ |

---

## Pipeline Stages

Each stage is an independently runnable module under `src/`, orchestrated end-to-end by `run_all.py`.

### Stage 1 — Vehicle Environment (`environment.py`)

`FCEVEnvironment` turns a driving cycle into power demand (`v`, `a`, `P_dem`) and exposes an adaptive state space. Standard mode uses `[v, a, P_dem, SOC, P_FC]` (5-dim); full adaptive mode adds hydrogen availability, hydrogen cost, renewable power, demand, and hydrogen storage (11-dim), selectable via `context_mode` ("vehicle" / "h2" / "h2re" / "full"). Actions are discretized fuel-cell power steps built from `fuel_cell.action_step_kw`.

### Stage 2 — Adaptive DQN (`dqn.py`, `nn.py`)

A from-scratch DQN — replay buffer, target network, **Double-DQN targets, Adam optimizer, Huber-style gradient clipping**, epsilon-greedy exploration — trained against an `MLP` (NumPy-only). Training uses **300 episodes per model** with **domain randomization** (renewable, demand, price and initial-tank profiles are re-drawn every episode), so the policy is not fitted to one synthetic trajectory. A fuel-cell **minimum on/off dwell time** and an explicit start/stop + degradation reward term limit FC cycling (`fuel_cell.min_dwell_s`, `reward_shaping.*`).

### Stage 3 — NSGA-II System Trade-offs (`nsga2.py`)

A standard multi-objective NSGA-II (fast non-dominated sorting + crowding distance) searches reward-weight combinations across seven objectives: hydrogen cost, CO₂, energy loss, power shortage, hydrogen shortage, and two durability objectives (degradation index, FC starts), each averaged over normal + stressed conditions (`stress_eval`). Objective-space de-duplication keeps the front diverse, and `results/nsga2_diagnostics.csv` reports the per-objective spread of the final front. The knee point sets the weights the adaptive DQN reshapes its reward around.

### Stage 4 — Hydrogen Supply-Chain GA (`supply_chain.py`)

A genetic algorithm over a chromosome encoding 3 production plants, 3 storage sites, and 3 transport routes (binary open/close + continuous allocation), repaired after crossover/mutation to keep at least one plant and one storage site active. `evaluate_chromosome()` scores candidate supply-chain configurations against the vehicle-level demand profile.

### Stage 5 — Monte Carlo Validation (`monte_carlo.py`)

**Success criterion:** a scenario succeeds iff `demand_satisfaction = min(1, available_H2 / demand) ≥ 0.95`; the framework target is `P(success) ≥ 0.95`, reported with a 95% Wilson interval.

**Scenario model** (all parameters in `monte_carlo.scenario_model`): solar `N(70, 28)` and wind `N(40, 18)` kW (truncated at 0); demand `LogNormal`; **renewable-shortage** events (10%: generation × U(0.3, 0.6)); **demand-surge** events (8%: demand × U(1.3, 1.8)); **supply disruptions** — each plant offline w.p. 5%, external supply cut w.p. 10%, storage derated to U(0.5, 0.8) w.p. 5%. Real data can replace the parametric draws (`data/real/`, see `src/real_data.py`).

**Design vs validation:** the supply chain is *designed* by a chance-constrained GA on one scenario set (`design_train_seed`) and *validated* on an independent 10,000-scenario set (`validation_seed`). `results/monte_carlo_design_comparison.csv` compares the robust design with the nominal single-scenario designs; `results/monte_carlo_breakdown.csv` gives P(success) conditional on each disruption type.

### Baselines & Ablations (`baselines.py`, `myopic.py`, `milp_like.py`)

- **`RuleBasedEMS`** / **`ThermostatEMS`** — conventional charge-sustaining and on/off hydrogen control
- **`WeightedMyopicEMS`** — instantaneous weighted-cost minimizer, used both as a baseline and inside NSGA-II evaluation
- **`MILPStyleEMS`** — single-objective, hydrogen-cost-minimizing allocator under power-balance and SOC constraints
- Ablations isolate what adaptivity buys: DQN+H2 context only, DQN+H2+renewable context, and the full proposed framework

### Driving Cycles (`driving_cycles.py`)

Four public-style speed-vs-time profiles — **WLTP**, **NEDC**, **US06**, **UDDS** — built from piecewise urban/highway segments, each summarizable via `cycle_summary()`.

### Figures & Dashboard (`make_figures.py`, `plots.py`, `web/app.py`)

`make_figures.py` renders each result as a full-page PNG + PDF (architecture, DQN training, power split, SOC trace, Pareto front, trade-offs, H2 comparison, adaptive-vs-standard, GA supply config, Monte Carlo histogram, stress scenarios, renewable/storage sensitivity, progression, closed-loop, reserve-k sweep, framework comparison) and stitches them into `all_figures.pdf`. `web/app.py` serves a lightweight Flask dashboard over the same CSVs for interactive inspection.

### Closed-Loop Re-optimization (`rerun_opt.py`)

Reruns NSGA-II, the supply-chain GA, Monte Carlo, and figure generation directly from an already-trained DQN checkpoint — no retraining required when only downstream stages change.

---

## Architecture

```mermaid
flowchart TD
    A["🚗 Driving Cycle\nWLTP / NEDC / US06 / UDDS"]:::gray
    B["🧭 FCEV Environment\nenvironment.py"]:::blue
    C["🎯 NSGA-II\nsystem-level weights"]:::amber
    D["🧠 Adaptive DQN\nvehicle + H2/renewable context"]:::teal
    E["⛓️ Supply-Chain GA\nproduction / storage / transport"]:::amber
    F["🎲 Monte Carlo\n10,000 scenarios"]:::purple
    G["📊 Figures + Flask Dashboard\nweb/app.py"]:::gray

    A --> B --> D
    C --> D
    D --> E --> F --> G

    classDef gray   fill:#e8e6e1,stroke:#9c9a92,color:#2C2C2A
    classDef teal   fill:#E1F5EE,stroke:#0F6E56,color:#085041
    classDef blue   fill:#E6F1FB,stroke:#185FA5,color:#0C447C
    classDef amber  fill:#FAEEDA,stroke:#854F0B,color:#633806
    classDef purple fill:#F1E6FB,stroke:#5F18A5,color:#3C0C7C
```

---

## Tech Stack

- **Core algorithms** — NumPy (vectorized DQN, NSGA-II, GA, Monte Carlo — no deep learning framework dependency)
- **Neural network** — from-scratch `MLP` (`nn.py`)
- **Visualization** — Matplotlib (`plots.py`, `make_figures.py`)
- **Dashboard** — Flask preview server over results CSVs/JSON

---

## Project Structure

```
HydroDrive-DQN/
│
├── src/                            # All pipeline logic
│   ├── __init__.py
│   ├── params.py                   # Loads vehicle_params.json, sets up data/results/figures/models dirs
│   ├── environment.py              # FCEVEnvironment — state, actions, adaptive context modes
│   ├── driving_cycles.py           # WLTP, NEDC, US06, UDDS speed-vs-time profiles
│   ├── nn.py                       # From-scratch MLP (NumPy)
│   ├── dqn.py                      # ReplayBuffer + DQNAgent, train_dqn(), rollout()
│   ├── nsga2.py                    # NSGA-II — non-dominated sorting, crowding distance
│   ├── supply_chain.py             # Hydrogen supply-chain GA — plants/storage/routes
│   ├── monte_carlo.py              # 10,000-scenario demand-satisfaction validation
│   ├── baselines.py                # RuleBasedEMS, ThermostatEMS
│   ├── myopic.py                   # WeightedMyopicEMS (used by NSGA-II + baseline)
│   ├── milp_like.py                # MILPStyleEMS — single-objective constrained allocator
│   ├── rerun_opt.py                # Re-run NSGA-II/GA/MC/figures from a trained DQN checkpoint
│   ├── make_figures.py             # Renders all 17 figures (PNG + PDF + combined PDF)
│   ├── plots.py                    # Individual figure-drawing functions
│   ├── io_csv.py                   # CSV read/write helpers, EMS_FIELDS schema
│   └── run_all.py                  # End-to-end orchestration — trains + evaluates everything
│
├── web/                             # Flask preview dashboard
│   ├── app.py                       # Serves results/figures over /api/*
│   └── index.html                   # Dashboard frontend
│
├── data/
│   └── vehicle_params.json          # Vehicle, battery, fuel-cell, hydrogen, emissions, DQN, NSGA-II config
│
├── models/                          # Trained DQN checkpoints (.npz), multi-seed / multi-k
├── figures/                          # Generated fig1–fig17 (PNG + PDF) + all_figures.pdf
├── results/                          # Generated CSVs (created on first run)
├── CITATION.cff                      # Citation metadata
├── requirements.txt
└── run.sh                            # Trains the model, writes CSVs and figures
```

---

## Run Locally

**Step 1 — Clone and install**

```bash
git clone https://github.com/ria0304/HydroDrive-DQN.git
cd HydroDrive-DQN
pip3 install --break-system-packages -r requirements.txt
```

**Step 2 — Train everything**

```bash
python src/run_all.py            # full run (300 episodes x 4 models x 5 seeds + k-sweep)
python src/run_all.py --quick    # ~2 min smoke test (tiny episodes/seeds/MC)
python src/run_all.py --episodes 150 --seeds 3 --mc 5000   # custom size
```

This trains the adaptive DQN (matched across multiple seeds), runs NSGA-II, the supply-chain GA, and the 10,000-scenario Monte Carlo validation, then writes CSVs to `results/`.

**Step 3 — Build the figures**

```bash
python3 src/make_figures.py
```

Rebuilds each figure as a full A4 page (PNG + PDF) under `figures/`, plus a combined `figures/all_figures.pdf`.

**Step 4 — (Optional) Preview dashboard**

```bash
python3 web/app.py
```

Open `http://localhost:8000` to browse training curves, the Pareto front, and Monte Carlo results interactively.

**Shortcut — steps 2+3 in one go**

```bash
bash run.sh
```

**Re-run downstream stages only** (already have a trained DQN checkpoint under `models/`):

```bash
python3 src/rerun_opt.py
```

---

## Outputs

| File | Contents |
|---|---|
| `results/dqn_training.csv` | Per-episode DQN training curve |
| `results/ems_results.csv` | Timestep-level EMS trace (power split, SOC, hydrogen) |
| `results/pareto_front.csv` | NSGA-II non-dominated solutions |
| `results/supply_chain_results.csv` | GA-optimized supply-chain configuration |
| `results/monte_carlo_results.csv` | Per-scenario demand-satisfaction outcomes |
| `results/performance_comparison.csv` | Proposed framework vs all baselines/ablations |
| `results/summary.json` | Dashboard summary payload |
| `figures/fig1_architecture.png` … `fig17_reserve_k_sweep.png` | One graph per page |
| `figures/all_figures.pdf` | All 17 figures combined |

---

## Baselines

- Rule-based EMS (charge-sustaining thermostat logic)
- Standard DQN (vehicle state only — no hydrogen/renewable context)
- MILP-style myopic optimizer (single-objective, constrained)
- Ablations: DQN+H2 context, DQN+H2+renewable context
- Full proposed framework (NSGA-II → adaptive DQN → supply-chain GA → Monte Carlo)

---

## Common Issues

| Problem | Fix |
|---|---|
| `ModuleNotFoundError` on startup | Run `pip3 install --break-system-packages -r requirements.txt` again |
| `results/` or `figures/` missing | Run `python3 src/run_all.py` before `make_figures.py` — figures are built from result CSVs |
| Flask dashboard shows "run the model first" | `results/summary.json` doesn't exist yet — run `src/run_all.py` |
| Run takes too long | Use `--quick`, or lower `dqn.episodes` / seeds in `data/vehicle_params.json` |
| Port 8000 already in use | `lsof -i :8000` to find the process, kill it, then restart `web/app.py` |
| Rerunning changes nothing | `rerun_opt.py` only touches NSGA-II/GA/MC/figures — retrain via `run_all.py` to change DQN behavior |

---

## Reviewer-response changes (v2)

See `docs/REVISION_NOTES.md` for the mapping from each reviewer comment to code, output files and manuscript text.

| Comment | Change | Where to check |
|---|---|---|
| Degenerate NSGA-II front | 7 objectives incl. durability, stress scenarios with real hydrogen shortage, station demand now drawn from the tank, objective-space de-duplication, larger search | `results/nsga2_diagnostics.csv`, `pareto_front.csv`, Fig. 7–8 |
| MC success 66.9% vs 95% target | chance-constrained robust GA, validated out-of-sample, with CI | `results/monte_carlo_design_comparison.csv`, Fig. 10 |
| +28% degradation / +59% FC starts | degradation + start penalty in reward, FC min dwell time | `results/adaptive_side_cost.csv` |
| 36 episodes / NumPy / synthetic | 300 episodes, Double-DQN + Adam, domain randomization, convergence report, real-data hook | `results/training_convergence.csv`, `data/real/` |
| Success criteria and disruption modelling undefined | defined and implemented (above) | `src/monte_carlo.py` docstring, `monte_carlo_breakdown.csv` |

---

## Future Scope

| Feature | Why |
|---|---|
| Real hydrogen station / weather data feeds | Replace synthetic renewable and price distributions with live data |
| PyTorch/JAX DQN backend | GPU acceleration for larger state/action spaces |
| Multi-vehicle fleet coordination | Extend single-vehicle EMS to fleet-level hydrogen allocation |
| Deployable API | Wrap `rerun_opt.py` behind an endpoint for on-demand re-optimization |

---

## Citation

If you use this work, please cite:

```bibtex
@inproceedings{ria2027hydrodrive,
  title     = {HydroDrive-DQN: A Deep Reinforcement Learning Framework for Co-Optimizing Fuel-Cell Electric Vehicle Energy Management and Resilient Hydrogen Supply Chains},
  author    = {Ria S and Mitakshi Sinha and Vansh Agrawal and Chirag Joshi},
  booktitle = {Proceedings of MARC 2027, SRHU University, Dehradun, India},
  publisher = {Springer},
  year      = {2027},
  note      = {Accepted; to appear}
}
```
