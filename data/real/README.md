# Real data (optional)

1. Copy `profile.template.csv` -> `profile.csv` and `scenarios.template.csv` -> `scenarios.csv`, replace the rows with measured data
   (any length; profiles are resampled to the driving-cycle length, scenarios are bootstrapped).
2. In `data/vehicle_params.json` set  `"data_source": {"mode": "csv", ...}`.
3. Run `python src/run_all.py`. If a file is missing the code prints a notice and falls back to synthetic data.

Columns are documented in `src/real_data.py`. Suggested sources: Renewables.ninja / NASA POWER (solar, wind),
a station dispensing log (demand), a published H2 retail price series (price).
