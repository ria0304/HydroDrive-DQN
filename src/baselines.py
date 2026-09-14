"""Rule-based EMS and non-adaptive policies."""

import numpy as np


class RuleBasedEMS:
    """Conventional thermostat / charge-sustaining EMS."""

    def __init__(self, env):
        self.env = env
        self.actions = env.actions
        self.n_actions = env.n_actions
        self.p_max = env.p["fuel_cell"]["p_max_kw"]
        self.soc_lo = 0.40
        self.soc_hi = 0.70
        self.soc_ref = env.p["battery"]["soc_ref"]

    def act(self, state, greedy=True):
        soc = float(state[3])
        p_dem = float(state[2]) * 80.0
        if soc < self.soc_lo:
            p_fc = min(self.p_max, max(p_dem, 0.0) + 12.0)
        elif soc > self.soc_hi:
            p_fc = max(0.0, min(p_dem * 0.35, self.p_max * 0.25))
        else:
            blend = (self.soc_hi - soc) / max(self.soc_hi - self.soc_lo, 1e-6)
            p_fc = np.clip(p_dem * (0.35 + 0.50 * blend), 0.0, self.p_max)
        idx = int(np.argmin(np.abs(self.actions - p_fc)))
        return idx


class ThermostatEMS:
    def __init__(self, env):
        self.env = env
        self.actions = env.actions
        self.p_max = env.p["fuel_cell"]["p_max_kw"]
        self.on = False

    def act(self, state, greedy=True):
        soc = float(state[3])
        p_dem = float(state[2]) * 80.0
        if soc < 0.35:
            self.on = True
        elif soc > 0.75:
            self.on = False
        p_fc = min(self.p_max * 0.55, max(p_dem, 8.0)) if self.on else 0.0
        return int(np.argmin(np.abs(self.actions - p_fc)))


def nearest_action(env, p_fc):
    return int(np.argmin(np.abs(env.actions - p_fc)))
