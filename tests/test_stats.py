import datetime as dt

import numpy as np
import pandas as pd
import pytest

from cf_usage_forecast import stats, synth

END = dt.date(2026, 12, 28)


def test_hampel_flags_spike_only():
    rng = np.random.default_rng(0)
    y = 10 + rng.normal(0, 0.1, 60)
    y[30] += 5
    cleaned, out = stats.hampel(y)
    assert out[30]
    assert out.sum() <= 2
    assert abs(cleaned[30] - 10) < 0.5


def test_hampel_does_not_flag_weekly_cycle():
    # Regression: a plain 7-day median flagged ordinary weekend dips as outliers, and
    # removing that noise made every interval too narrow.
    s = synth.series(180, level=1e5, annual_growth=0.2, end=END, seed=5, spike_rate=0)
    _, out = stats.hampel(np.log1p(s.to_numpy()))
    assert out.sum() <= 1


def test_trend_test_recovers_known_growth():
    s = synth.series(365, level=1e6, annual_growth=0.40, end=END, seed=3)
    t = stats.trend_test(s)
    assert t.growth_lo < 0.40 < t.growth_hi
    assert t.p_value < 0.01


def test_trend_test_flat_series_not_significant():
    s = synth.series(365, level=1e6, annual_growth=0.0, end=END, seed=4, spike_rate=0)
    t = stats.trend_test(s)
    assert t.growth_lo < 0 < t.growth_hi


def test_trend_test_needs_eight_weeks():
    s = synth.series(40, level=1e6, annual_growth=0.4, end=END)
    assert stats.trend_test(s).annual_growth is None


def test_short_history_is_not_forecast():
    s = synth.series(20, level=1e5, annual_growth=0.1, end=END)
    fc = stats.forecast("x", s)
    assert fc.tier == "none"
    assert len(fc.dates) == 0 and fc.models_used == []


def test_annual_total_matches_compounding_growth():
    # 40%/yr compounding: next-year total / current run-rate = 0.4 / ln(1.4) ~ 1.19
    s = synth.series(365, level=1e6, annual_growth=0.40, end=END, seed=1)
    fc = stats.forecast("x", s, n_paths=1000)
    run = fc.fitted_history.iloc[-28:].mean() * 365
    ratio = fc.total_next["p50"] / run
    assert 1.05 < ratio < 1.35
    assert fc.total_next["p10"] < fc.total_next["p50"] < fc.total_next["p90"]
    assert fc.tier == "good"


def test_bands_are_ordered():
    s = synth.series(120, level=5e4, annual_growth=0.2, end=END, seed=2)
    fc = stats.forecast("x", s, horizon=90, n_paths=500)
    assert np.all(fc.lo95 <= fc.lo80) and np.all(fc.lo80 <= fc.median)
    assert np.all(fc.median <= fc.hi80) and np.all(fc.hi80 <= fc.hi95)
    assert len(fc.dates) == 90 and fc.dates[0] == s.index[-1] + pd.Timedelta(days=1)


def test_level_metric_has_no_total():
    s = synth.series(60, level=1e9, annual_growth=0.5, end=END, spike_rate=0)
    fc = stats.forecast("x", s, kind="level", horizon=30, n_paths=300)
    assert fc.total_next == {}
    assert len(fc.median) == 30


@pytest.mark.parametrize("value", [0.0, 5.0])
def test_constant_series_does_not_crash(value):
    idx = pd.date_range("2026-09-01", periods=60, freq="D")
    fc = stats.forecast("x", pd.Series(value, index=idx), horizon=30, n_paths=200)
    assert np.allclose(fc.median, value, atol=1e-6)


def test_interval_coverage_is_calibrated():
    """80% band for a 60-day total should cover the truth about 80% of the time.

    Measured on this generator: 0.88 with no spikes, 0.80 at 2 spikes/yr, 0.70 at 6/yr
    (60 trials each). The bounds leave room for sampling error over 40 trials.
    """
    rng = np.random.default_rng(11)
    hits, hits95 = [], []
    for i in range(40):
        g = rng.uniform(-0.3, 0.6)
        lvl = rng.uniform(1e3, 1e6)
        full = synth.series(240, level=lvl, annual_growth=g, end=END, seed=100 + i)
        hist, future = full.iloc[:180], full.iloc[180:]
        fc = stats.forecast("x", hist, horizon=60, n_paths=400, seed=i)
        tot = future.sum()
        hits.append(fc.total_next["p10"] <= tot <= fc.total_next["p90"])
        hits95.append(fc.total_next["p2.5"] <= tot <= fc.total_next["p97.5"])
    coverage = float(np.mean(hits))
    assert 0.65 <= coverage <= 0.97, coverage
    assert float(np.mean(hits95)) >= 0.8


def test_robust_trend_band_is_narrowest_near_the_data():
    # Regression: slope uncertainty pivoted at day 0 made the band at the forecast
    # origin as wide as a 2x extrapolation.
    s = synth.series(180, level=1e5, annual_growth=0.3, end=END, seed=9, spike_rate=0)
    m = stats.RobustTrend(np.log1p(s.to_numpy()))
    m.resid = np.zeros_like(m.resid)  # isolate the slope-uncertainty component
    p = m.paths(180, 4000, np.random.default_rng(0))
    w = np.percentile(p, 90, axis=0) - np.percentile(p, 10, axis=0)
    # Pivot at mid-history: width ratio ~ (180-90)/(360-90) = 0.33; a day-0 pivot gives 0.5.
    assert w[0] / w[-1] < 0.4


def test_long_horizon_hedge_keeps_coverage():
    """90 days of history, 365-day total: the 80% band must not collapse (was 0.57)."""
    rng = np.random.default_rng(5)
    hits = []
    for i in range(20):
        g = rng.uniform(-0.3, 0.8)
        full = synth.series(
            455, level=rng.uniform(1e3, 1e6), annual_growth=g, end=END, seed=300 + i
        )
        fc = stats.forecast("x", full.iloc[:90], horizon=365, n_paths=400, seed=i)
        hits.append(fc.total_next["p10"] <= full.iloc[90:].sum() <= fc.total_next["p90"])
        if fc.models_used != ["seasonal naive"]:
            assert "robust trend" in fc.models_used  # the hedge is present
    assert np.mean(hits) >= 0.7


def test_sparse_offline_series_is_not_forecast():
    # Two observations a year apart must not become a "good" 365-day history.
    idx = pd.to_datetime(["2025-12-01", "2026-12-01"])
    fc = stats.forecast("x", pd.Series([1e9, 2e9], index=idx), kind="level", horizon=30)
    assert fc.tier == "none" and fc.observed_days == 2


def test_hedge_is_added_when_cv_prefers_a_damped_model(monkeypatch):
    s = synth.series(90, level=1e5, annual_growth=0.3, end=END, seed=2)
    monkeypatch.setattr(
        stats,
        "cross_validate",
        lambda y, observed=None: {
            "seasonal naive": 1.0,
            "recent level": 2.0,
            "damped-trend ETS": 0.5,
            "robust trend": 3.0,
        },
    )
    fc = stats.forecast("x", s, horizon=365, n_paths=300)
    assert fc.models_used == ["damped-trend ETS", "robust trend"]
    fc = stats.forecast("x", s, horizon=60, n_paths=300)  # horizon < history: no hedge
    assert fc.models_used == ["damped-trend ETS"]
