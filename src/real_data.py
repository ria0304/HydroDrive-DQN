"""Optional real-data hooks (replace the synthetic profiles / scenario draws).

Set  "data_source": {"mode": "csv", ...}  in data/vehicle_params.json and drop files in data/real/.

data/real/profile.csv  (hourly or finer time series, any length; resampled to the driving-cycle length)
    columns (all optional, use what you have):
      solar_kw, wind_kw          renewable output at the site (kW)   | or solar_cf, wind_cf (0-1 capacity factors)
      demand_kg_h                station hydrogen demand (kg/h)
      h2_price_usd_kg            hydrogen price (USD/kg)

data/real/scenarios.csv  (one row per historical day/period; bootstrapped by the Monte Carlo)
    columns:
      solar_kw, wind_kw          (or renewable_kw = solar + wind)
      demand_kg_h

Suggested sources: Renewables.ninja or NASA POWER (solar/wind), a station's own dispensing log (demand),
a published H2 retail price series (price).
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]

SOLAR_INSTALLED_KW = 80.0
WIND_INSTALLED_KW = 50.0


def _mode(params):
    return str(params.get("data_source", {}).get("mode", "synthetic")).lower()


def _read(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    if not path.exists():
        return None
    import csv
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return None
    cols = {}
    for k in rows[0].keys():
        try:
            cols[k.strip()] = np.array([float(r[k]) for r in rows], dtype=np.float64)
        except (TypeError, ValueError):
            pass
    return cols


def _resample(x, n):
    if len(x) == n:
        return x.copy()
    src = np.linspace(0.0, 1.0, len(x))
    dst = np.linspace(0.0, 1.0, n)
    return np.interp(dst, src, x)


def load_context_profile(params, n):
    """Return dict(p_solar, p_wind, station_demand, h2_price) of length n, or None."""
    if _mode(params) != "csv":
        return None
    cols = _read(params["data_source"].get("profile_csv", "data/real/profile.csv"))
    if cols is None:
        print("[real_data] profile.csv not found -> using synthetic profiles", flush=True)
        return None
    out = {}
    if "solar_kw" in cols:
        out["p_solar"] = _resample(cols["solar_kw"], n)
    elif "solar_cf" in cols:
        out["p_solar"] = SOLAR_INSTALLED_KW * _resample(cols["solar_cf"], n)
    if "wind_kw" in cols:
        out["p_wind"] = _resample(cols["wind_kw"], n)
    elif "wind_cf" in cols:
        out["p_wind"] = WIND_INSTALLED_KW * _resample(cols["wind_cf"], n)
    if "demand_kg_h" in cols:
        out["station_demand"] = _resample(cols["demand_kg_h"], n)
    if "h2_price_usd_kg" in cols:
        out["h2_price"] = _resample(cols["h2_price_usd_kg"], n)
    return out or None


def load_scenario_pool(params):
    """Return dict(solar, wind, demand) arrays for bootstrap Monte Carlo, or None."""
    if _mode(params) != "csv":
        return None
    cols = _read(params["data_source"].get("scenario_csv", "data/real/scenarios.csv"))
    if cols is None:
        print("[real_data] scenarios.csv not found -> using synthetic scenario model", flush=True)
        return None
    if "demand_kg_h" not in cols:
        return None
    if "solar_kw" in cols and "wind_kw" in cols:
        solar, wind = cols["solar_kw"], cols["wind_kw"]
    elif "renewable_kw" in cols:
        solar, wind = 0.64 * cols["renewable_kw"], 0.36 * cols["renewable_kw"]
    else:
        return None
    return {"solar": solar, "wind": wind, "demand": cols["demand_kg_h"]}
