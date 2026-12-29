"""Reproduce the README "Validation" table: interval coverage on synthetic series.

uv run python scripts/calibrate.py          # about 30 seconds
"""

import datetime as dt

import numpy as np

from cf_usage_forecast import stats, synth

END = dt.date(2026, 12, 28)
ROWS = [  # history days, horizon days, spikes per year, scenario
    (180, 60, 0, "growth continues"),
    (180, 60, 2, "growth continues"),
    (180, 60, 6, "growth continues"),
    (365, 365, 2, "growth continues"),
    (90, 365, 2, "growth continues"),
    (90, 365, 2, "growth stops at the forecast start"),
]


def coverage(hist, hor, spikes, scenario, n=40, seed=5):
    rng = np.random.default_rng(seed)
    h80, h95 = [], []
    for i in range(n):
        g = rng.uniform(-0.3, 0.8)
        lvl = rng.uniform(1e3, 1e6)
        full = synth.series(
            hist + hor, level=lvl, annual_growth=g, end=END, seed=300 + i, spike_rate=spikes / 365
        )
        if scenario.startswith("growth stops"):
            adj = np.ones(len(full))
            adj[hist:] = (1 + g) ** (-(np.arange(hor) + 1) / 365)
            full = full * adj
        fc = stats.forecast("x", full.iloc[:hist], horizon=hor, n_paths=400, seed=i)
        t, q = full.iloc[hist:].sum(), fc.total_next
        h80.append(q["p10"] <= t <= q["p90"])
        h95.append(q["p2.5"] <= t <= q["p97.5"])
    return np.mean(h80), np.mean(h95)


if __name__ == "__main__":
    print("| History | Horizon | Scenario | Spikes/yr | 80% band | 95% band |")
    print("| --- | --- | --- | --- | --- | --- |")
    for hist, hor, spikes, sc in ROWS:
        c80, c95 = coverage(hist, hor, spikes, sc)
        print(f"| {hist} d | {hor} d | {sc} | {spikes} | {c80:.2f} | {c95:.2f} |")
