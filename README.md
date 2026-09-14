# Adaptive FCEV-Hydrogen Co-Optimization

Resilience-aware NSGA-II -> adaptive reward/context -> hydrogen-aware DQN -> hydrogen supply-chain GA -> Monte Carlo feedback.

The novelty is the adaptive coupling, not the individual algorithms.

## Pipeline

1. NSGA-II searches system-level weights: hydrogen cost, CO2, energy loss, resilience.
2. Adaptive DQN allocates fuel-cell vs battery power using vehicle state plus hydrogen/renewable context.
3. Reward weights change with hydrogen availability, hydrogen cost, renewable power, and demand.
4. A genetic algorithm updates production, storage, and transport.
5. Monte Carlo (10,000 scenarios) estimates demand-satisfaction probability (success if >= 95%).

## Run

```bash
# Install dependencies
pip3 install --break-system-packages -r requirements.txt

# Train Adaptive DQN, NSGA-II, GA, Monte Carlo
python3 src/run_all.py

# Rebuild each figure as a full A4 page (PNG + PDF)
python3 src/make_figures.py
```

## Outputs

- `results/dqn_training.csv`
- `results/ems_results.csv`
- `results/pareto_front.csv`
- `results/supply_chain_results.csv`
- `results/monte_carlo_results.csv`
- `results/performance_comparison.csv`
- `figures/fig1_architecture.png` ... `fig11_framework.png` (one graph per page)
- matching `figures/fig*.pdf` pages
- `figures/all_figures.pdf` (11 pages, one graph each)

## Baselines

- Rule-based EMS
- Standard DQN (vehicle state only)
- MILP-style myopic optimizer
- Ablations: DQN+H2, DQN+H2+renewable
- Full proposed framework
