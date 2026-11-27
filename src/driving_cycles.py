"""Public-style driving cycles: WLTP, NEDC, US06, UDDS (speed vs time)."""

import numpy as np


def _piecewise(segments, dt=1.0):
    """segments: list of (duration_s, v_start_kmh, v_end_kmh) or (duration, v_const)."""
    speeds = []
    for seg in segments:
        if len(seg) == 2:
            dur, v = seg
            n = max(1, int(round(dur / dt)))
            speeds.append(np.full(n, float(v)))
        else:
            dur, v0, v1 = seg
            n = max(1, int(round(dur / dt)))
            speeds.append(np.linspace(float(v0), float(v1), n, endpoint=False))
    v = np.concatenate(speeds)
    t = np.arange(len(v), dtype=float) * dt
    return t, v


def nedc(dt=1.0):
    urban = []
    for _ in range(4):
        urban += [
            (11, 0),
            (4, 0, 15),
            (8, 15),
            (5, 15, 0),
            (21, 0),
            (12, 0, 32),
            (24, 32),
            (11, 32, 0),
            (21, 0),
            (26, 0, 50),
            (12, 50),
            (8, 50, 35),
            (13, 35),
            (12, 35, 0),
            (7, 0),
        ]
    extra = [
        (20, 0),
        (41, 0, 70),
        (50, 70),
        (8, 70, 50),
        (69, 50),
        (13, 50, 70),
        (50, 70),
        (35, 70, 100),
        (30, 100),
        (20, 100, 120),
        (10, 120),
        (34, 120, 0),
        (20, 0),
    ]
    return _piecewise(urban + extra, dt)


def wltp(dt=1.0):
    segs = [
        (10, 0),
        (15, 0, 25),
        (20, 25),
        (12, 25, 12),
        (8, 12),
        (18, 12, 40),
        (30, 40),
        (10, 40, 22),
        (12, 22),
        (20, 22, 56),
        (40, 56),
        (15, 56, 35),
        (18, 35),
        (22, 35, 0),
        (12, 0),
        (18, 0, 45),
        (25, 45),
        (12, 45, 70),
        (50, 70),
        (16, 70, 50),
        (20, 50),
        (22, 50, 85),
        (45, 85),
        (18, 85, 60),
        (15, 60),
        (20, 60, 90),
        (40, 90),
        (25, 90, 0),
        (15, 0),
        (30, 0, 80),
        (25, 80),
        (20, 80, 110),
        (55, 110),
        (18, 110, 95),
        (20, 95),
        (22, 95, 125),
        (40, 125),
        (30, 125, 90),
        (15, 90),
        (25, 90, 0),
        (20, 0),
        (35, 0, 100),
        (20, 100),
        (25, 100, 131),
        (50, 131),
        (20, 131, 110),
        (18, 110),
        (22, 110, 80),
        (15, 80),
        (28, 80, 0),
        (18, 0),
    ]
    return _piecewise(segs, dt)


def us06(dt=1.0):
    segs = [
        (5, 0),
        (8, 0, 50),
        (10, 50),
        (6, 50, 80),
        (12, 80),
        (8, 80, 55),
        (8, 55),
        (10, 55, 105),
        (20, 105),
        (8, 105, 88),
        (10, 88),
        (12, 88, 120),
        (25, 120),
        (10, 120, 95),
        (12, 95),
        (8, 95, 70),
        (10, 70),
        (15, 70, 128),
        (18, 128),
        (12, 128, 90),
        (10, 90),
        (10, 90, 50),
        (8, 50),
        (12, 50, 0),
        (10, 0),
        (8, 0, 60),
        (10, 60),
        (14, 60, 110),
        (16, 110),
        (10, 110, 75),
        (8, 75),
        (12, 75, 0),
        (8, 0),
    ]
    return _piecewise(segs, dt)


def udds(dt=1.0):
    segs = [
        (20, 0),
        (18, 0, 32),
        (20, 32),
        (12, 32, 0),
        (15, 0),
        (22, 0, 45),
        (28, 45),
        (14, 45, 22),
        (18, 22),
        (20, 22, 55),
        (35, 55),
        (16, 55, 30),
        (22, 30),
        (18, 30, 0),
        (20, 0),
        (25, 0, 40),
        (30, 40),
        (15, 40, 65),
        (40, 65),
        (18, 65, 35),
        (20, 35),
        (22, 35, 50),
        (25, 50),
        (16, 50, 0),
        (25, 0),
        (20, 0, 28),
        (18, 28),
        (24, 28, 48),
        (22, 48),
        (18, 48, 0),
        (30, 0),
    ]
    return _piecewise(segs, dt)


CYCLES = {
    "WLTP": wltp,
    "NEDC": nedc,
    "US06": us06,
    "UDDS": udds,
}


def get_cycle(name="WLTP", dt=1.0):
    if name not in CYCLES:
        raise ValueError(f"Unknown cycle {name}. Choose from {list(CYCLES)}")
    t, v = CYCLES[name](dt)
    return t, v


def cycle_summary(name, dt=1.0):
    t, v = get_cycle(name, dt)
    return {
        "name": name,
        "duration_s": float(t[-1] + dt),
        "distance_km": float(np.trapezoid(v / 3.6, t) / 1000.0),
        "v_mean_kmh": float(np.mean(v)),
        "v_max_kmh": float(np.max(v)),
        "n_steps": int(len(v)),
    }
