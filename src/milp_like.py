"""Myopic constrained allocator used as a MILP-style single-objective baseline."""

import numpy as np


class MILPStyleEMS:
    """Minimize hydrogen cost subject to power balance and SOC band."""

    def __init__(self, env):
        self.env = env
        self.actions = env.actions

    def act(self, state, greedy=True):
        env = self.env
        soc = float(state[3])
        p_dem = float(state[2]) * 80.0
        soc_min = env.p["battery"]["soc_min"]
        soc_max = env.p["battery"]["soc_max"]
        p_dis = env.p["battery"]["p_discharge_max_kw"]
        p_ch = env.p["battery"]["p_charge_max_kw"]
        best_i = 0
        best_j = 1e18
        for i, p_fc in enumerate(self.actions):
            p_bat = p_dem - p_fc
            if p_bat > p_dis + 1e-6:
                continue
            if p_bat < -p_ch - 1e-6:
                continue
            if soc <= soc_min + 0.02 and p_bat > 0:
                continue
            if soc >= soc_max - 0.02 and p_bat < 0:
                continue
            mdot = env.hydrogen_rate(p_fc)
            eta = env.fc_efficiency(p_fc) if p_fc > 0 else 0.55
            j = mdot * 4.5 + 0.002 * (p_fc - 0.35 * env.p["fuel_cell"]["p_max_kw"]) ** 2
            j += 0.15 * (soc - env.p["battery"]["soc_ref"]) ** 2
            j += 0.01 * abs(p_bat)
            j -= 0.002 * eta
            if j < best_j:
                best_j = j
                best_i = i
        return best_i
