# Revision notes — reviewer comments → code → manuscript text

Run `python src/run_all.py` (or `--quick` first), then fill the `[...]` placeholders from the named result files.
Do not quote numbers in the paper until you have read them from your own run.

---

## 1. NSGA-II Pareto front degenerate (~1e-6 spread)

**Causes found**
- The degradation weight `w_D` was multiplied by 0.01 in the reward and in the myopic scorer, so it had no influence on behaviour.
- Station hydrogen demand was never drawn from the tank, so `H_shortage` was identically 0 and `P_unmet` nearly constant.
- Only 16 individuals x 10 generations.

**Changes**
- `reward_shaping.deg_scale` (0.3) replaces the 0.01 factor; objectives now include `deg_index` and `fc_starts_mean` (7 total).
- `environment.py`: FC consumption and station demand are both drawn from storage; stress scenarios start with a nearly empty tank (`stress_eval`).
- `nsga2.py`: objective-space de-duplication (`dedup_tol`), 32 x 25 search, diagnostics file, degenerate-front warning.

**Check:** `results/nsga2_diagnostics.csv` (`relative_spread` per objective), `results/pareto_front.csv` (distinct rows), Fig. 7–8.

**Manuscript text (LaTeX)**
```latex
The NSGA-II search was run with a population of 32 for 25 generations over seven objectives
(hydrogen cost, CO$_2$, energy loss, unmet power, hydrogen shortage, degradation index and fuel-cell starts),
each averaged over normal, low-renewable, low-hydrogen and demand-surge conditions.
Near-duplicate solutions in objective space are removed during survivor selection. The final front contains
[N] distinct solutions; the spread of each objective across the front is reported in Table~[X].
```

---

## 2. Monte Carlo success only 66.9% vs the 95% target

**Cause:** the GA was tuned to one nominal scenario (renewables 110, demand 8), so it chose a very small store (about 12 units of capacity) that the scenario spread then exposed.

**Changes**
- `supply_chain.py`: `optimize_robust()` — chance-constrained GA, `fitness = E[cost] + lambda * max(0, target - p_hat)`, evaluated on 600 sampled scenarios; storage scale gene may reach 2.5x.
- Validation uses an independent scenario set; P(success) is reported with a 95% Wilson interval.
- In a 3,000-scenario check during development, the old nominal design scored about 56% and the robust design about 99.9%. Your 10,000-scenario run will give the final numbers.

**Check:** `results/monte_carlo_design_comparison.csv` (`p_success`, `ci95_low`, `mean_h2_cost`). Report the cost increase of the robust design honestly: reliability is paid for with a larger store.

**Manuscript text**
```latex
The supply chain is designed with a chance-constrained genetic algorithm that minimizes expected cost subject to
$P(\text{demand satisfaction}\ge 0.95)\ge 0.97$ on 600 design scenarios, and is validated on 10{,}000 independent
scenarios. The robust design achieves $P=[X]$ (95\% CI [$a$, $b$]) versus $[Y]$ for the design optimized at the
nominal operating point, at an expected hydrogen cost of [C$_1$] versus [C$_2$] (Table~[T]).
```

---

## 3. Adaptive DQN: +28% degradation, +59% FC starts

**Changes**
- Reward: degradation term now active (`deg_scale`) and explicit `start_penalty` per start/stop event.
- Environment: minimum FC on/off dwell time `fuel_cell.min_dwell_s` (20 s). It applies to every controller (rule-based, MILP-style, DQNs), so comparisons stay fair.

**Check:** `results/adaptive_side_cost.csv` — compare `degradation_pct_vs_ref` and `fc_starts_pct_vs_ref`. If starts are still high, raise `start_penalty` (0.05 -> 0.1) or `min_dwell_s` (20 -> 30); if H2 savings vanish, lower them. I could not tune these without your full run.

**Manuscript text**
```latex
To limit fuel-cell cycling, a minimum on/off dwell time of 20\,s is enforced for all controllers and the reward
includes a degradation term and a per-start penalty. Relative to the context-only Adaptive DQN, the proposed
framework changes degradation by [$\Delta_D$]\% and fuel-cell starts by [$\Delta_S$]\% (Table~[X]).
```

---

## 4. 36 episodes, NumPy MLP, fully synthetic data

**Changes**
- 300 episodes per model (60 for each reserve-k fine-tune); Double-DQN, Adam, Huber-style gradient clipping.
- Domain randomization every episode (renewable x U(0.4,1.25), demand x U(0.7,1.8), price x U(0.8,1.4), profile phase shift, initial/max tank size); evaluation uses fixed unseen profiles.
- `results/training_convergence.csv`: first-vs-last-window reward per model and seed.
- `src/real_data.py` + `data/real/`: plug in measured solar/wind/demand/price (`data_source.mode = "csv"`). Without real files the data are still synthetic — say so in the limitations.

**Manuscript text**
```latex
Each agent is trained for 300 episodes with per-episode randomization of renewable output, demand, price and
initial storage, using Double-DQN targets and the Adam optimizer, across five random seeds. All environment data are
synthetic; calibrating the profiles to measured station and weather data is left to future work.
```
(If you supply real data, replace the last sentence with the source and period.)

---

## 5. Define success criteria; explain disruption / renewable-shortage / demand modelling

Implemented and documented in `src/monte_carlo.py` (module docstring) and in the README, Stage 5.

**Manuscript text**
```latex
\textbf{Success criterion.} A scenario is successful if demand satisfaction
$\min(1,\,H_{\text{avail}}/D)\ge 0.95$; the design target is a success probability of at least 0.95.
\textbf{Uncertainty model.} Solar and wind output are drawn from truncated normal distributions; a renewable-shortage
event (probability 0.10) scales both by $U(0.3,0.6)$. Demand is log-normal with a surge event (probability 0.08,
scale $U(1.3,1.8)$). Supply disruptions: each plant is offline with probability 0.05, external supply is cut with
probability 0.10, and storage availability is derated to $U(0.5,0.8)$ with probability 0.05.
```
Table of P(success) conditional on each event: `results/monte_carlo_breakdown.csv`.

---

## Known limitations to state
- Supply-chain availability credits 35% of installed storage capacity per period, so very large stores can saturate P(success); report the cost of the robust design alongside it.
- P_unmet varies little across candidate weights (it is bounded by battery/FC limits); the front's spread comes mainly from cost, CO2, loss, hydrogen shortage and durability objectives.
