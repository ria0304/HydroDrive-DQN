"""Weight-sensitive myopic EMS used by NSGA-II and the optimization baseline."""

import numpy as np


class WeightedMyopicEMS:
    """Pick discrete P_FC that minimizes the instantaneous weighted cost."""

    def __init__(self, env, weights, adaptive=False):
        self.env = env
        self.weights = dict(weights)
        self.adaptive = adaptive
        self.actions = env.actions

    def act(self, state, greedy=True):
        env = self.env
        w = env.adaptive_weights(self.weights) if self.adaptive else self.weights
        k = min(env.k, env.n - 1)
        p_dem = float(env.p_dem[k])
        dt = env.dt
        bat = env.p["battery"]
        fc = env.p["fuel_cell"]

        p_fc = self.actions.copy()
        ramp = fc["ramp_max_kw_s"] * dt
        p_fc = np.clip(p_fc, env.p_fc - ramp, env.p_fc + ramp)
        p_bat = p_dem - p_fc

        valid = (p_bat <= bat["p_discharge_max_kw"] + 1e-9) & (p_bat >= -bat["p_charge_max_kw"] - 1e-9)
        if env.soc <= bat["soc_min"] + 0.01:
            valid &= p_bat <= 0.2
        if env.soc >= bat["soc_max"] - 0.01:
            valid &= p_bat >= -0.2
        if not np.any(valid):
            valid[:] = True

        pos = p_bat >= 0
        e_from = np.where(pos, (p_bat * dt / 3600.0) / bat["eta_discharge"], 0.0)
        e_to = np.where(~pos, (-p_bat * dt / 3600.0) * bat["eta_charge"], 0.0)
        soc_n = np.clip(env.soc - e_from / bat["e_max_kwh"] + e_to / bat["e_max_kwh"], 0.0, 1.0)
        bat_loss = np.where(pos, e_from * (1.0 - bat["eta_discharge"]), (-p_bat * dt / 3600.0) * (1.0 - bat["eta_charge"]))

        mdot = env.hydrogen_rate(p_fc)
        m_h2 = mdot * dt
        eta = env.fc_efficiency(p_fc)
        fc_loss = np.where(p_fc > 0, (p_fc * dt / 3600.0) * (1.0 - eta), 0.0)
        e_loss = fc_loss + bat_loss
        c_h2 = env.h2_price[k] * m_h2
        rsv = env.p.get("reserve", {})
        soc_base = float(rsv.get("soc_base", bat["soc_ref"]))
        k_res = float(rsv.get("soc_reserve_k", 0.0))
        marg = float(rsv.get("soc_pullback_margin", 0.05))
        pull = float(rsv.get("soc_pullback", 0.0))
        last = env.p_fc
        start_stop = ((last < 1.0) & (p_fc >= 1.0)) | ((last >= 1.0) & (p_fc < 1.0))
        d_deg = 0.02 * np.abs(p_fc - last) + 0.4 * (p_fc > fc["p_high_kw"]) + 0.8 * start_stop.astype(float)
        h_required = m_h2 + env.station_demand[k] * (dt / 3600.0)
        p_risk = np.where(h_required > 1e-9, np.maximum(0.0, (h_required - env.h_avail) / h_required), 0.0)
        r_t = env._reserve_risk()
        soc_t = np.clip(soc_base + k_res * r_t, bat["soc_min"] + 0.05, bat["soc_max"])
        soc_dev = soc_n - soc_t
        p_soc = soc_dev ** 2 + pull * np.maximum(0.0, np.abs(soc_dev) - marg)
        green_frac = np.clip(env.p_re[k] / 130.0, 0.0, 1.0)
        grid_term = np.maximum(0.0, -np.minimum(p_bat, 0.0)) * (dt / 3600.0) * (1.0 - green_frac)

        j = (
            w["w_H"] * env._normalize_reward_component("c_h2", c_h2)
            + w["w_E"] * env._normalize_reward_component("e_loss", e_loss)
            + w["w_SOC"] * env._normalize_reward_component("p_soc", p_soc)
            + w["w_D"] * env._normalize_reward_component("d_deg", d_deg) * env.deg_scale
            + env.start_penalty * start_stop.astype(float)
            + w.get("w_C", 0.4) * env._normalize_reward_component("grid_term", grid_term)
            + w["w_R"] * env._normalize_reward_component("p_risk", p_risk)
            + 0.05 * np.maximum(0.0, bat["soc_min"] - soc_n)
        )
        j = np.where(valid, j, np.inf)
        return int(np.argmin(j))
