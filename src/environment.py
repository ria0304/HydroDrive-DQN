"""FCEV vehicle + hydrogen/renewable context environment."""

import numpy as np

from .driving_cycles import get_cycle
from .real_data import load_context_profile


LHV_H2_KWH_PER_KG = 120.0 / 3.6  # 33.333 kWh/kg


class FCEVEnvironment:
    """
    Adaptive hydrogen-aware FCEV EMS environment.

    State (full / adaptive):
      [v, a, P_dem, SOC, P_FC, H_avail, C_H2, P_RE, D, H_store]
    State (standard DQN):
      [v, a, P_dem, SOC, P_FC]
    Action:
      discretized fuel-cell power P_FC
    """

    def __init__(self, params, cycle_name="WLTP", seed=0, context_mode="full"):
        self.p = params
        rs = params.get("reward_shaping", {})
        self.deg_scale = float(rs.get("deg_scale", 0.01))        # weight of FC degradation in reward
        self.start_penalty = float(rs.get("start_penalty", 0.0))  # per FC start/stop event
        self.h_store_init_scale = 1.0
        self.cycle_name = cycle_name
        self.context_mode = context_mode
        self.rng = np.random.default_rng(seed)
        self.dt = 1.0
        self.t, self.v_kmh = get_cycle(cycle_name, dt=self.dt)
        self.n = len(self.v_kmh)
        self.v = self.v_kmh / 3.6
        self.a = np.zeros_like(self.v)
        self.a[1:] = np.diff(self.v) / self.dt
        self.p_dem = self._power_demand()
        self.actions = self._build_actions()
        self.n_actions = len(self.actions)
        self.state_dim = {
            "vehicle": 5,
            "h2": 7,
            "h2re": 9,
            "full": 11,
        }.get(context_mode, 11)
        self._init_context_profiles()
        self._init_reward_normalization()
        self.reset()

    def _build_actions(self):
        fc = self.p["fuel_cell"]
        step = fc["action_step_kw"]
        pmax = fc["p_max_kw"]
        return np.arange(0.0, pmax + 1e-9, step)

    def _power_demand(self):
        veh = self.p["vehicle"]
        m = veh["mass_kg"]
        g = veh["gravity"]
        f_roll = m * g * veh["rolling_coeff"]
        f_aero = 0.5 * veh["air_density"] * veh["drag_coeff"] * veh["frontal_area_m2"] * self.v ** 2
        f_acc = m * self.a
        f_trac = f_roll + f_aero + f_acc
        p_mech = f_trac * self.v / 1000.0
        eta = veh["drive_efficiency"]
        p = np.where(p_mech >= 0.0, p_mech / eta, p_mech * veh["regen_efficiency"])
        p += veh["aux_power_kw"]
        return p

    def _init_context_profiles(self):
        n = self.n
        t_norm = np.linspace(0.0, 1.0, n)
        solar = np.clip(np.sin(np.pi * np.clip((t_norm - 0.05) / 0.9, 0, 1)) ** 1.4, 0, 1)
        wind = 0.45 + 0.35 * np.sin(2 * np.pi * t_norm * 3.0 + 0.4)
        wind += 0.1 * self.rng.normal(0, 1, n)
        wind = np.clip(wind, 0.05, 1.0)
        self.p_solar = 80.0 * solar
        self.p_wind = 50.0 * wind
        self.p_re = self.p_solar + self.p_wind
        demand_shape = 0.55 + 0.45 * (0.5 + 0.5 * np.sin(2 * np.pi * t_norm - 0.8))
        self.station_demand = 6.0 * demand_shape
        price_base = self.p["hydrogen"]["price_base_usd_per_kg"]
        self.h2_price = price_base * (0.85 + 0.35 * (1.0 - solar) + 0.1 * self.rng.random(n))
        self.h_prod_cap = self.p["hydrogen"]["h_prod_max_kg_h"]
        self.h_store_max = self.p["hydrogen"]["h_store_max_kg"]
        real = load_context_profile(self.p, n)
        if real:
            for key, arr in real.items():
                setattr(self, key, arr)
            self.p_re = self.p_solar + self.p_wind
        self._base_ctx = {
            "p_solar": self.p_solar.copy(), "p_wind": self.p_wind.copy(),
            "station_demand": self.station_demand.copy(), "h2_price": self.h2_price.copy(),
            "h_store_max": float(self.h_store_max),
        }

    def randomize_context(self, rng):
        """Domain randomization: re-draw renewable / demand / price / storage context."""
        b = self._base_ctx
        n = self.n
        shift = int(rng.integers(-max(1, n // 20), max(1, n // 20) + 1))
        re_s = rng.uniform(0.4, 1.25)
        dem_s = rng.uniform(0.7, 1.8)
        pr_s = rng.uniform(0.8, 1.4)
        self.p_solar = np.roll(b["p_solar"], shift) * re_s
        self.p_wind = np.clip(b["p_wind"] * (1.0 + 0.15 * rng.normal(0, 1, n)), 0.0, None) * re_s
        self.p_re = self.p_solar + self.p_wind
        self.station_demand = b["station_demand"] * dem_s * np.clip(1.0 + 0.1 * rng.normal(0, 1, n), 0.3, None)
        self.h2_price = b["h2_price"] * pr_s * np.clip(1.0 + 0.05 * rng.normal(0, 1, n), 0.5, None)
        self.h_store_max = b["h_store_max"] * rng.uniform(0.5, 1.0)
        # 25% of episodes start with a nearly empty tank so the policy sees hydrogen scarcity
        self.h_store_init_scale = rng.uniform(0.005, 0.05) if rng.random() < 0.25 else rng.uniform(0.15, 1.0)

    def restore_context(self):
        b = self._base_ctx
        self.p_solar = b["p_solar"].copy()
        self.p_wind = b["p_wind"].copy()
        self.p_re = self.p_solar + self.p_wind
        self.station_demand = b["station_demand"].copy()
        self.h2_price = b["h2_price"].copy()
        self.h_store_max = b["h_store_max"]
        self.h_store_init_scale = 1.0

    def _init_reward_normalization(self):
        self._reward_scales = {
            "c_h2": 2.0,
            "e_loss": 0.5,
            "p_soc": 0.05,
            "d_deg": 50.0,
            "p_risk": 0.2,
            "grid_term": 0.1,
        }
        self._reward_count = 0
        self._reward_sum = {k: 0.0 for k in self._reward_scales}
        self._reward_sum_sq = {k: 0.0 for k in self._reward_scales}

    def _normalize_reward_component(self, key, value):
        scale = self._reward_scales.get(key, 1.0)
        return value / max(scale, 1e-8)

    def _update_reward_stats(self, components):
        self._reward_count += 1
        for k, v in components.items():
            if k in self._reward_scales:
                self._reward_sum[k] += v
                self._reward_sum_sq[k] += v * v

    def reset(self, soc=None, h_store=None):
        bat = self.p["battery"]
        h = self.p["hydrogen"]
        self.k = 0
        self.soc = float(bat["soc_init"] if soc is None else soc)
        self.p_fc = 0.0
        h0 = float(h["h_store_init_kg"]) * float(self.h_store_init_scale) if h_store is None else float(h_store)
        self.h_store = float(min(h0, self.h_store_max))
        self.fc_dwell_s = 1e9
        self.h_avail = self._available_h2()
        self.risk_t = 0.0
        self.soc_target = float(self.p.get("reserve", {}).get("soc_base", bat["soc_ref"]))
        self.done = False
        self.last_p_fc = 0.0
        self.metrics = {
            "h2_kg": 0.0,
            "energy_loss_kwh": 0.0,
            "co2_kg": 0.0,
            "cost_usd": 0.0,
            "degradation": 0.0,
            "risk": 0.0,
            "grid_kwh": 0.0,
            "fc_starts": 0,
            "fc_ramp_violations": 0,
            "power_balance_errors": 0,
            "p_unmet_kwh": 0.0,
            "h_shortage_kg": 0.0,
        }
        self.trace = []
        return self._state()

    def _available_h2(self):
        h = self.p["hydrogen"]
        k = min(self.k, self.n - 1)
        prod = self._electrolyzer_prod(self.p_re[k])
        return self.h_store + prod * (self.dt / 3600.0) + h["external_avail_kg_h"] * (self.dt / 3600.0)

    def _electrolyzer_prod(self, p_re_kw):
        h = self.p["hydrogen"]
        p_el = min(float(p_re_kw), 200.0)
        kg_h = p_el * h["eta_electrolyzer"] / LHV_H2_KWH_PER_KG
        return float(min(max(kg_h, 0.0), h["h_prod_max_kg_h"]))

    def _blend_risk(self, p_risk_h2, p_unmet_frac):
        """Combine hydrogen-shortage risk and power-shortage risk into R_t^risk in [0,1]."""
        alpha = float(self.p.get("reserve", {}).get("risk_blend_alpha", 0.5))
        r = alpha * float(np.clip(p_risk_h2, 0.0, 1.0)) + (1.0 - alpha) * float(np.clip(p_unmet_frac, 0.0, 1.0))
        return float(np.clip(r, 0.0, 1.0))

    def _soc_reserve_target(self, r_t):
        """SOC_target,t = SOC_base + k * R_t^risk  (dynamic reserve)."""
        bat = self.p["battery"]
        rsv = self.p.get("reserve", {})
        target = float(rsv.get("soc_base", bat["soc_ref"])) + float(rsv.get("soc_reserve_k", 0.0)) * float(
            np.clip(r_t, 0.0, 1.0)
        )
        return float(np.clip(target, bat["soc_min"] + 0.05, bat["soc_max"]))

    def _reward_soc_pullback(self, soc_dev):
        """Symmetric penalty pulling SOC back to the dynamic reserve target (both
        above and below), so holding the reserve is what costs H2."""
        rsv = self.p.get("reserve", {})
        pull = float(rsv.get("soc_pullback", 0.0))
        margin = float(rsv.get("soc_pullback_margin", 0.05))
        return soc_dev ** 2 + pull * max(0.0, abs(soc_dev) - margin)

    def _risk_power_component(self):
        """Fraction of battery discharge power needed to cover near-future demand the FC
        cannot yet ramp to — the forward-looking electrical reserve requirement."""
        fc = self.p["fuel_cell"]
        bat = self.p["battery"]
        rsv = self.p.get("reserve", {})
        L = max(1, int(round(float(rsv.get("lookahead_s", 12.0)) / self.dt)))
        k = min(self.k, self.n - 1)
        end = min(self.n, k + L)
        d_fut = float(np.max(self.p_dem[k:end]))
        rampable = min(self.p_fc + fc["ramp_max_kw_s"] * self.dt * max(1, L // 2), fc["p_max_kw"])
        gap = max(0.0, d_fut - rampable)
        return float(np.clip(gap / max(bat["p_discharge_max_kw"], 1e-6), 0.0, 1.0))

    def _risk_h2_component(self):
        """Projected tank depletion within the horizon relative to horizon demand
        (0 when the store is plentiful) — the forward-looking H2 scarcity signal."""
        h = self.p["hydrogen"]
        rsv = self.p.get("reserve", {})
        L = max(1, int(round(float(rsv.get("lookahead_s", 12.0)) / self.dt)))
        k = min(self.k, self.n - 1)
        tau = L * self.dt
        d_rate = self.station_demand[k] / 3600.0 + self.hydrogen_rate(self.p_fc)
        p_rate = self._electrolyzer_prod(self.p_re[k]) / 3600.0 + h["external_avail_kg_h"] / 3600.0
        demand_tau = d_rate * tau
        if demand_tau <= 1e-9:
            return 0.0
        return float(np.clip(max(0.0, demand_tau - (self.h_avail + p_rate * tau)) / demand_tau, 0.0, 1.0))

    def _reserve_risk(self):
        """R_t^risk = alpha*R_h2 + (1-alpha)*R_power in [0,1], forward-looking reserve requirement."""
        return self._blend_risk(self._risk_h2_component(), self._risk_power_component())

    def fc_efficiency(self, p_fc):
        pmax = self.p["fuel_cell"]["p_max_kw"]
        p = np.asarray(p_fc, dtype=np.float64)
        x = np.clip(p / pmax, 0.0, 1.0)
        eta = 0.42 + 0.22 * np.exp(-((x - 0.35) ** 2) / 0.08) - 0.08 * x
        eta = np.clip(eta, 0.35, 0.62)
        eta = np.where(p <= 1e-6, 0.0, eta)
        if np.ndim(p) == 0:
            return float(eta)
        return eta

    def hydrogen_rate(self, p_fc):
        p = np.asarray(p_fc, dtype=np.float64)
        eta = self.fc_efficiency(p)
        rate = np.where(p <= 1e-6, 0.0, (p / 3600.0) / (np.maximum(eta, 1e-6) * LHV_H2_KWH_PER_KG))
        if np.ndim(p) == 0:
            return float(rate)
        return rate

    def _state(self):
        k = min(self.k, self.n - 1)
        vehicle = np.array(
            [
                self.v[k] / 40.0,
                np.clip(self.a[k] / 3.0, -1.5, 1.5),
                self.p_dem[k] / 80.0,
                self.soc,
                self.p_fc / self.p["fuel_cell"]["p_max_kw"],
            ],
            dtype=np.float64,
        )
        if self.context_mode == "vehicle":
            return vehicle
        h = self.p["hydrogen"]
        h_avail_n = self.h_avail / max(h["h_store_max_kg"], 1.0)
        c_h2_n = self.h2_price[k] / 8.0
        p_re_n = self.p_re[k] / 150.0
        dem_n = self.station_demand[k] / 10.0
        store_n = self.h_store / max(h["h_store_max_kg"], 1.0)
        if self.context_mode == "h2":
            return np.concatenate([vehicle, [h_avail_n, c_h2_n]])
        if self.context_mode == "h2re":
            return np.concatenate([vehicle, [h_avail_n, c_h2_n, p_re_n, dem_n]])
        return np.concatenate([vehicle, [h_avail_n, c_h2_n, p_re_n, dem_n, store_n, float(self.soc_target)]])

    def adaptive_weights(self, base_w):
        """w_t = f(H_avail, C_H2, P_RE, D_t) — smooth adaptation mechanism."""
        k = min(self.k, self.n - 1)
        h = self.p["hydrogen"]
        h_frac = np.clip(self.h_avail / max(h["h_store_max_kg"] * 0.5, 1e-6), 0.0, 2.0)
        price_frac = self.h2_price[k] / max(h["price_base_usd_per_kg"], 1e-6)
        re_frac = np.clip(self.p_re[k] / 120.0, 0.0, 2.0)
        dem_frac = np.clip(self.station_demand[k] / 6.0, 0.0, 2.0)
        w = dict(base_w)
        w["w_H"] = base_w["w_H"] * np.clip(0.7 + 0.3 * price_frac, 0.5, 1.5)
        w["w_R"] = base_w["w_R"] * np.clip(0.6 + 0.6 * (1.0 - np.clip(h_frac, 0.0, 1.0)) + 0.2 * dem_frac, 0.3, 2.0)
        w["w_E"] = base_w["w_E"] * np.clip(0.8 + 0.2 * (1.0 - re_frac * 0.5), 0.5, 1.5)
        w["w_SOC"] = base_w["w_SOC"] * np.clip(0.85 + 0.15 * (1.0 if h_frac < 0.4 else 0.5), 0.6, 1.5)
        w["w_D"] = base_w["w_D"]
        w["w_C"] = base_w["w_C"] * np.clip(1.0 + 0.15 * (1.0 - re_frac), 0.6, 1.3)
        return w

    def step(self, action_idx, weights, adaptive=True):
        if self.done:
            raise RuntimeError("Episode finished. Call reset().")
        k = self.k
        dt = self.dt
        fc = self.p["fuel_cell"]
        bat = self.p["battery"]
        hpar = self.p["hydrogen"]
        em = self.p["emissions"]

        # Redesigned reserve risk (action-independent, forward-looking)
        self.risk_t = self._reserve_risk()
        self.soc_target = self._soc_reserve_target(self.risk_t)

        p_fc_cmd = float(self.actions[int(action_idx)])

        # Minimum on/off dwell time: limits FC start/stop cycling (durability constraint)
        dwell = float(fc.get("min_dwell_s", 0.0))
        if dwell > 0.0:
            was_on = self.last_p_fc >= 1.0
            want_on = p_fc_cmd >= 1.0
            if was_on != want_on and self.fc_dwell_s < dwell:
                if was_on:
                    p_fc_cmd = max(p_fc_cmd, float(fc.get("p_idle_kw", 4.0)))
                elif self.soc > bat["soc_min"] + 0.08 and float(self.p_dem[k]) <= 0.8 * bat["p_discharge_max_kw"]:
                    p_fc_cmd = 0.0

        ramp = fc["ramp_max_kw_s"] * dt
        p_fc_lo = float(max(self.p_fc - ramp, fc["p_min_kw"]))
        p_fc_hi = float(min(self.p_fc + ramp, fc["p_max_kw"]))
        p_fc = float(np.clip(p_fc_cmd, p_fc_lo, p_fc_hi))

        p_dem = float(self.p_dem[k])

        can_discharge = self.soc > bat["soc_min"] + 1e-4
        can_charge = self.soc < bat["soc_max"] - 1e-4
        p_max_dis = bat["p_discharge_max_kw"] if can_discharge else 0.0
        p_min_ch = -bat["p_charge_max_kw"] if can_charge else 0.0

        p_bat = float(np.clip(p_dem - p_fc, p_min_ch, p_max_dis))
        new_fc = p_dem - p_bat
        if abs(new_fc - p_fc) > 1e-6:
            p_fc = float(np.clip(new_fc, p_fc_lo, p_fc_hi))
            p_bat = float(np.clip(p_dem - p_fc, p_min_ch, p_max_dis))

        unmet = max(0.0, p_dem - p_fc - p_bat)
        excess = max(0.0, p_fc + p_bat - p_dem)

        balance_residual = p_dem - (p_fc + p_bat)
        at_fc_hi = p_fc >= p_fc_hi - 1e-6
        at_fc_lo = p_fc <= p_fc_lo + 1e-6
        bat_sat_hi = p_bat >= p_max_dis - 1e-6
        bat_sat_lo = p_bat <= p_min_ch + 1e-6
        if balance_residual > 1e-3:
            balance_ok = 1.0 if (at_fc_hi and bat_sat_hi) else 0.0
        elif balance_residual < -1e-3:
            balance_ok = 1.0 if (at_fc_lo and bat_sat_lo) else 0.0
        else:
            balance_ok = 1.0

        e_bat_kwh = bat["e_max_kwh"]
        if p_bat >= 0.0:
            e_from = (p_bat * dt / 3600.0) / bat["eta_discharge"]
            self.soc -= e_from / e_bat_kwh
            bat_loss = e_from * (1.0 - bat["eta_discharge"])
        else:
            e_to = (-p_bat * dt / 3600.0) * bat["eta_charge"]
            self.soc += e_to / e_bat_kwh
            bat_loss = (-p_bat * dt / 3600.0) * (1.0 - bat["eta_charge"])
        self.soc = float(np.clip(self.soc, bat["soc_min"], bat["soc_max"]))

        mdot = self.hydrogen_rate(p_fc)
        m_h2 = mdot * dt
        eta_fc = self.fc_efficiency(p_fc)
        fc_loss = (p_fc * dt / 3600.0) * (1.0 - eta_fc) if p_fc > 0 else 0.0

        prod_kg_h = self._electrolyzer_prod(self.p_re[k])
        prod_kg = prod_kg_h * (dt / 3600.0)
        ext_kg = hpar["external_avail_kg_h"] * (dt / 3600.0)
        # hydrogen requested this step: vehicle (FC) consumption + station demand D_t
        h_required = m_h2 + self.station_demand[k] * (dt / 3600.0)
        h_pre = self.h_store + prod_kg + ext_kg          # what can be served this step
        if h_required > 1e-9:
            p_risk = max(0.0, (h_required - h_pre) / h_required)
        else:
            p_risk = 0.0
        # Both FC consumption and station demand are drawn from storage (external supply covers first),
        # so demand fluctuations / supply disruptions actually deplete the tank.
        self.h_store = float(np.clip(self.h_store + prod_kg - max(h_required - ext_kg, 0.0), 0.0, self.h_store_max))
        self.h_avail = self.h_store + ext_kg

        c_h2 = self.h2_price[k] * m_h2
        e_loss = fc_loss + bat_loss
        unmet_frac = unmet / max(p_dem, 1e-6)
        soc_dev = self.soc - self.soc_target
        p_soc = self._reward_soc_pullback(soc_dev)
        start_stop = 1.0 if (self.last_p_fc < 1.0 and p_fc >= 1.0) or (self.last_p_fc >= 1.0 and p_fc < 1.0) else 0.0
        d_deg = 0.02 * abs(p_fc - self.last_p_fc) + 0.4 * (1.0 if p_fc > fc["p_high_kw"] else 0.0) + 0.8 * start_stop
        green_frac = np.clip(self.p_re[k] / 130.0, 0.0, 1.0)
        co2 = m_h2 * (green_frac * em["green_kgco2_per_kgh2"] + (1.0 - green_frac) * em["grey_kgco2_per_kgh2"])
        grid_term = max(0.0, -min(p_bat, 0.0)) * (dt / 3600.0) * (1.0 - green_frac)

        raw_components = {
            "c_h2": c_h2,
            "e_loss": e_loss,
            "p_soc": p_soc,
            "d_deg": d_deg,
            "p_risk": p_risk,
            "grid_term": grid_term,
        }
        self._update_reward_stats(raw_components)

        norm_c_h2 = self._normalize_reward_component("c_h2", c_h2)
        norm_e_loss = self._normalize_reward_component("e_loss", e_loss)
        norm_p_soc = self._normalize_reward_component("p_soc", p_soc)
        norm_d_deg = self._normalize_reward_component("d_deg", d_deg)
        norm_p_risk = self._normalize_reward_component("p_risk", p_risk)
        norm_grid = self._normalize_reward_component("grid_term", grid_term)

        w = self.adaptive_weights(weights) if adaptive else dict(weights)
        reward = -(
            w["w_H"] * norm_c_h2
            + w["w_E"] * norm_e_loss
            + w["w_SOC"] * norm_p_soc
            + w["w_D"] * norm_d_deg * self.deg_scale
            + w.get("w_C", 0.4) * norm_grid
            + w["w_R"] * norm_p_risk
        )
        reward -= self.start_penalty * start_stop
        if self.soc <= bat["soc_min"] + 0.01:
            reward -= 0.8
        if unmet > 1.0:
            reward -= 0.5 * unmet / 20.0

        self.metrics["h2_kg"] += m_h2
        self.metrics["energy_loss_kwh"] += e_loss
        self.metrics["co2_kg"] += co2
        self.metrics["cost_usd"] += c_h2
        self.metrics["degradation"] += d_deg
        self.metrics["risk"] += p_risk
        self.metrics["grid_kwh"] += grid_term
        self.metrics["fc_starts"] += start_stop
        self.metrics["p_unmet_kwh"] += unmet * (dt / 3600.0)
        self.metrics["h_shortage_kg"] += p_risk * h_required if h_required > 1e-9 else 0.0
        if p_fc - self.last_p_fc > ramp + 1e-6 or self.last_p_fc - p_fc > ramp + 1e-6:
            self.metrics["fc_ramp_violations"] += 1
        if balance_ok < 0.5:
            self.metrics["power_balance_errors"] += 1

        self.trace.append(
            {
                "time": float(self.t[k]),
                "speed": float(self.v_kmh[k]),
                "P_demand": p_dem,
                "P_fc": p_fc,
                "P_battery": float(p_bat),
                "SOC": self.soc,
                "H2_consumption": m_h2,
                "efficiency": eta_fc,
                "H_avail": self.h_avail,
                "C_H2": float(self.h2_price[k]),
                "P_RE": float(self.p_re[k]),
                "demand": float(self.station_demand[k]),
                "H_store": self.h_store,
                "SOC_target": self.soc_target,
                "R_risk": self.risk_t,
                "reward": reward,
                "risk": p_risk,
                "balance_ok": balance_ok,
            }
        )

        self.fc_dwell_s = 0.0 if start_stop > 0.5 else self.fc_dwell_s + dt
        self.last_p_fc = p_fc
        self.p_fc = p_fc
        self.k += 1
        self.done = self.k >= self.n
        return self._state(), float(reward), self.done, {
            "unmet": unmet,
            "m_h2": m_h2,
            "p_risk": p_risk,
            "p_fc": p_fc,
            "p_bat": p_bat,
        }
