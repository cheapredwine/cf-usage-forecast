"""Synthetic usage with known trend, weekly cycle and spikes, for demos and tests."""

from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd


def series(
    days: int,
    *,
    level: float,
    annual_growth: float,
    weekly_amp: float = 0.25,
    noise: float = 0.12,
    spike_rate: float = 2 / 365,
    end: dt.date | None = None,
    seed: int = 1,
) -> pd.Series:
    """A synthetic daily series with known annual growth, weekly cycle, noise and spikes."""
    rng = np.random.default_rng(seed)
    end = end or dt.date.today() - dt.timedelta(days=1)
    idx = pd.date_range(end - dt.timedelta(days=days - 1), end, freq="D")
    t = np.arange(days)
    log = (
        np.log(level)
        + np.log1p(annual_growth) * t / 365
        + weekly_amp * np.sin(2 * np.pi * idx.day_of_week.to_numpy() / 7)
        + rng.normal(0, noise, days)
    )
    v = np.exp(log)
    # Spikes arrive independently each day (Poisson-like), so a spike in the history
    # says nothing about whether the future has one. A fixed spike count would make
    # history and future anti-correlated and break interval calibration tests.
    hit = rng.random(days) < spike_rate
    v[hit] *= rng.uniform(4, 10, size=int(hit.sum()))
    return pd.Series(np.round(v), index=idx)


def demo_set(end: dt.date | None = None) -> dict[str, pd.Series]:
    """The four synthetic series used by the `demo` command."""
    return {
        "http_requests": series(365, level=2.0e6, annual_growth=0.40, end=end, seed=1),
        "http_bytes": series(365, level=9.0e10, annual_growth=0.25, end=end, seed=2),
        "workers_requests": series(31, level=4.0e5, annual_growth=1.0, end=end, seed=3),
        "r2_operations": series(90, level=3.0e4, annual_growth=-0.2, end=end, seed=4),
    }
