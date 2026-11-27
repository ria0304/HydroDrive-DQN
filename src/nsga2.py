"""NSGA-II for system-level trade-offs: cost, CO2, energy loss, resilience."""

import csv

import numpy as np


def _dominates(a, b):
    return np.all(a <= b) and np.any(a < b)


def fast_non_dominated_sort(objs):
    n = len(objs)
    S = [[] for _ in range(n)]
    n_dom = np.zeros(n, dtype=int)
    fronts = [[]]
    rank = np.zeros(n, dtype=int)
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if _dominates(objs[p], objs[q]):
                S[p].append(q)
            elif _dominates(objs[q], objs[p]):
                n_dom[p] += 1
        if n_dom[p] == 0:
            rank[p] = 0
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt = []
        for p in fronts[i]:
            for q in S[p]:
                n_dom[q] -= 1
                if n_dom[q] == 0:
                    rank[q] = i + 1
                    nxt.append(q)
        i += 1
        fronts.append(nxt)
    fronts.pop()
    return fronts, rank


def crowding_distance(objs, front):
    m = objs.shape[1]
    dist = np.zeros(len(front))
    if len(front) <= 2:
        dist[:] = np.inf
        return dist
    fobj = objs[front]
    for k in range(m):
        order = np.argsort(fobj[:, k])
        dist[order[0]] = np.inf
        dist[order[-1]] = np.inf
        lo, hi = fobj[order[0], k], fobj[order[-1], k]
        span = hi - lo if hi > lo else 1.0
        for i in range(1, len(front) - 1):
            dist[order[i]] += (fobj[order[i + 1], k] - fobj[order[i - 1], k]) / span
    return dist


def tournament(rank, crowd, rng):
    i, j = rng.integers(0, len(rank), size=2)
    if rank[i] < rank[j]:
        return i
    if rank[j] < rank[i]:
        return j
    return i if crowd[i] >= crowd[j] else j


def sbx_crossover(p1, p2, rng, eta=15.0, prob=0.9, bounds=None):
    c1, c2 = p1.copy(), p2.copy()
    if rng.random() > prob:
        return c1, c2
    for k in range(len(p1)):
        if rng.random() > 0.5:
            continue
        u = rng.random()
        if u <= 0.5:
            beta = (2 * u) ** (1.0 / (eta + 1.0))
        else:
            beta = (1.0 / (2.0 * (1.0 - u))) ** (1.0 / (eta + 1.0))
        c1[k] = 0.5 * ((1 + beta) * p1[k] + (1 - beta) * p2[k])
        c2[k] = 0.5 * ((1 - beta) * p1[k] + (1 + beta) * p2[k])
    if bounds is not None:
        lo, hi = bounds
        c1 = np.clip(c1, lo, hi)
        c2 = np.clip(c2, lo, hi)
    return c1, c2


def poly_mutation(x, rng, eta=20.0, prob=0.15, bounds=None):
    y = x.copy()
    for k in range(len(x)):
        if rng.random() > prob:
            continue
        u = rng.random()
        if u < 0.5:
            delta = (2 * u) ** (1.0 / (eta + 1.0)) - 1.0
        else:
            delta = 1.0 - (2 * (1 - u)) ** (1.0 / (eta + 1.0))
        y[k] = y[k] + delta * 0.25
    if bounds is not None:
        lo, hi = bounds
        y = np.clip(y, lo, hi)
    return y


def unique_indices(objs, tol):
    """Indices of objective vectors that are not within `tol` (normalized, L-inf) of an earlier one."""
    x = np.asarray(objs, dtype=np.float64)
    span = np.ptp(x, axis=0)
    span[span < 1e-12] = 1.0
    xn = (x - x.min(axis=0)) / span
    keep = []
    for i in range(len(xn)):
        if all(np.max(np.abs(xn[i] - xn[j])) >= tol for j in keep):
            keep.append(i)
    return keep


class NSGA2:
    """
    Decision variables: [w_H, w_E, w_SOC, w_D, w_R]
    Objectives (all minimized):
        H2_cost, CO2, energy_loss, P_unmet, H_shortage      (system-level)
        deg_index, fc_starts_mean                            (durability trade-off)
    Diversity safeguards against a degenerate front:
        * objective-space de-duplication at survivor selection (cfg dedup_tol)
        * diagnostics: per-objective spread of the final front vs. all evaluated solutions
    """

    DEFAULT_OBJ = ["H2_cost", "CO2", "energy_loss", "P_unmet", "H_shortage", "deg_index", "fc_starts_mean"]

    def __init__(self, evaluate_fn, cfg, bounds=None, seed=0, with_resilience=True, obj_names=None):
        self.evaluate_fn = evaluate_fn
        self.cfg = cfg
        self.pop_size = int(cfg.get("pop_size", 32))
        self.n_gen = int(cfg.get("n_gen", 25))
        self.cx_prob = cfg.get("crossover_prob", 0.9)
        self.mut_prob = cfg.get("mutation_prob", 0.2)
        self.dedup_tol = float(cfg.get("dedup_tol", 1e-3))
        self.min_spread = float(cfg.get("min_pareto_spread", 0.02))
        self.with_resilience = with_resilience
        self.obj_names = list(obj_names or self.DEFAULT_OBJ)
        self.n_obj = len(self.obj_names)
        self.n_var = 5
        if bounds is None:
            lo = np.array([0.2, 0.1, 0.5, 0.1, 0.2])
            hi = np.array([3.0, 2.0, 4.0, 2.0, 5.0])
        else:
            lo, hi = bounds
        self.lo, self.hi = lo, hi
        self.rng = np.random.default_rng(seed)
        self.diagnostics = []
        self._all_objs = []

    def _decode(self, x):
        return {
            "w_H": float(x[0]),
            "w_E": float(x[1]),
            "w_SOC": float(x[2]),
            "w_D": float(x[3]),
            "w_R": float(x[4]) if self.with_resilience else 0.0,
            "w_C": 0.4,
        }

    def _eval_pop(self, pop):
        objs = []
        extras = []
        for x in pop:
            o, extra = self.evaluate_fn(self._decode(x))
            o = np.asarray(o, dtype=np.float64)
            if o.shape[0] != self.n_obj:
                raise ValueError(f"evaluate_fn returned {o.shape[0]} objectives, expected {self.n_obj}: {self.obj_names}")
            objs.append(o)
            extras.append(extra)
        objs = np.array(objs, dtype=np.float64)
        self._all_objs.append(objs.copy())
        return objs, extras

    def _select_survivors(self, mix_objs):
        """Non-dominated sort + crowding on the de-duplicated pool."""
        keep = unique_indices(mix_objs, self.dedup_tol)
        if len(keep) < self.pop_size:  # not enough distinct points: top up with duplicates
            rest = [i for i in range(len(mix_objs)) if i not in set(keep)]
            keep = keep + rest[: self.pop_size - len(keep)]
        keep = np.array(keep, dtype=int)
        sub = mix_objs[keep]
        fronts, _ = fast_non_dominated_sort(sub)
        new_idx = []
        for fr in fronts:
            if len(new_idx) + len(fr) <= self.pop_size:
                new_idx.extend(fr)
            else:
                cd = crowding_distance(sub, fr)
                order = np.argsort(-cd)
                need = self.pop_size - len(new_idx)
                new_idx.extend([fr[k] for k in order[:need]])
                break
        return [int(keep[i]) for i in new_idx]

    def run(self, log_path=None):
        pop = self.rng.uniform(self.lo, self.hi, size=(self.pop_size, self.n_var))
        objs, extras = self._eval_pop(pop)
        history = []
        tag = "R" if self.with_resilience else "noR"
        for gen in range(self.n_gen):
            fronts, rank = fast_non_dominated_sort(objs)
            crowd = np.zeros(self.pop_size)
            for fr in fronts:
                cd = crowding_distance(objs, fr)
                for i, idx in enumerate(fr):
                    crowd[idx] = cd[i]
            offspring = []
            while len(offspring) < self.pop_size:
                i = tournament(rank, crowd, self.rng)
                j = tournament(rank, crowd, self.rng)
                c1, c2 = sbx_crossover(
                    pop[i], pop[j], self.rng, prob=self.cx_prob, bounds=(self.lo, self.hi)
                )
                c1 = poly_mutation(c1, self.rng, prob=self.mut_prob, bounds=(self.lo, self.hi))
                c2 = poly_mutation(c2, self.rng, prob=self.mut_prob, bounds=(self.lo, self.hi))
                offspring.append(c1)
                if len(offspring) < self.pop_size:
                    offspring.append(c2)
            off = np.array(offspring)
            off_objs, off_extras = self._eval_pop(off)
            mix = np.vstack([pop, off])
            mix_objs = np.vstack([objs, off_objs])
            mix_extras = extras + off_extras
            new_idx = self._select_survivors(mix_objs)
            pop = mix[new_idx]
            objs = mix_objs[new_idx]
            extras = [mix_extras[i] for i in new_idx]
            f0, _ = fast_non_dominated_sort(objs)
            f0 = f0[0]
            best = {"gen": gen + 1, "n_front": len(f0), "n_unique_front": len(unique_indices(objs[f0], self.dedup_tol))}
            for ni, oname in enumerate(self.obj_names):
                best[f"min_{oname}"] = float(np.min(objs[f0, ni]))
            history.append(best)
            if (gen + 1) % 5 == 0 or gen == 0 or gen + 1 == self.n_gen:
                print(
                    f"[NSGA-II {tag}] gen {gen+1:02d}/{self.n_gen}  front={best['n_front']} "
                    f"(distinct {best['n_unique_front']})  H2cost={best['min_H2_cost']:.3f}  "
                    f"CO2={best['min_CO2']:.3f}  E_loss={best['min_energy_loss']:.3f}  "
                    f"P_unmet={best['min_P_unmet']:.4f}  H_short={best['min_H_shortage']:.4f}",
                    flush=True,
                )
        fronts, rank = fast_non_dominated_sort(objs)
        front = fronts[0]
        # final front: drop objective-space duplicates
        uniq = unique_indices(objs[front], self.dedup_tol)
        front = [front[i] for i in uniq]

        all_objs = np.vstack(self._all_objs)
        self.diagnostics = []
        rel_spreads = []
        for ni, oname in enumerate(self.obj_names):
            f_rng = float(np.ptp(objs[front, ni])) if len(front) else 0.0
            a_rng = float(np.ptp(all_objs[:, ni]))
            rel = f_rng / a_rng if a_rng > 1e-12 else 0.0
            if a_rng > 1e-12:
                rel_spreads.append(rel)
            self.diagnostics.append({
                "objective": oname,
                "front_min": float(np.min(objs[front, ni])), "front_max": float(np.max(objs[front, ni])),
                "front_range": f_rng, "all_evaluated_range": a_rng, "relative_spread": rel,
                "n_front_distinct": len(front),
            })
        if (not rel_spreads) or max(rel_spreads) < self.min_spread or len(front) < 3:
            print(
                f"[NSGA-II {tag}] WARNING: front is nearly degenerate "
                f"(distinct={len(front)}, max relative spread={max(rel_spreads) if rel_spreads else 0:.4f}). "
                "Increase nsga2.pop_size / n_gen or the stress severity in 'stress_eval'.",
                flush=True,
            )
        else:
            print(f"[NSGA-II {tag}] front: {len(front)} distinct solutions, "
                  f"max relative objective spread {max(rel_spreads):.3f}", flush=True)

        pareto = []
        for i in front:
            w = self._decode(pop[i])
            row = {"solution_id": len(pareto) + 1}
            for ni, oname in enumerate(self.obj_names):
                row[oname] = float(objs[i, ni])
            row.update({"w_H": w["w_H"], "w_E": w["w_E"], "w_SOC": w["w_SOC"], "w_D": w["w_D"], "w_R": w["w_R"]})
            if i < len(extras) and extras[i]:
                for k, v in extras[i].items():
                    row.setdefault(k, v)
            pareto.append(row)
        if log_path and pareto:
            keys = list(pareto[0].keys())
            with open(log_path, "w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=keys)
                wr.writeheader()
                wr.writerows(pareto)
        knee = _knee_point(objs[front], [self._decode(pop[i]) for i in front])
        return pareto, knee, history


def _knee_point(objs, weights):
    x = objs.copy()
    span = np.ptp(x, axis=0)
    span[span == 0] = 1.0
    xn = (x - x.min(axis=0)) / span
    d = np.linalg.norm(xn, axis=1)
    i = int(np.argmin(d))
    return weights[i], objs[i]
