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


def test_trend_test_needs_a_quarter_of_weeks():
    s = synth.series(84, level=1e6, annual_growth=0.4, end=END)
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
    assert np.mean(hits) >= 0.7


def test_sparse_offline_series_is_not_forecast():
    # Two observations a year apart must not become a "good" 365-day history.
    idx = pd.to_datetime(["2025-12-01", "2026-12-01"])
    fc = stats.forecast("x", pd.Series([1e9, 2e9], index=idx), kind="level", horizon=30)
    assert fc.tier == "none" and fc.observed_days == 2


def test_hedge_is_added_only_when_the_trend_model_is_competitive(monkeypatch):
    s = synth.series(90, level=1e5, annual_growth=0.3, end=END, seed=2)

    def cv(rt):
        return lambda y, observed=None: {
            "seasonal naive": 1.0,
            "recent level": 2.0,
            "damped-trend ETS": 0.5,
            "robust trend": rt,
        }

    monkeypatch.setattr(stats, "cross_validate", cv(0.6))  # within 25% of the best
    fc = stats.forecast("x", s, horizon=365, n_paths=300)
    assert fc.models_used == ["damped-trend ETS", "robust trend"]
    fc = stats.forecast("x", s, horizon=60, n_paths=300)  # horizon < history: no hedge
    assert fc.models_used == ["damped-trend ETS"]
    # Regression: a trend model scoring far worse than the benchmark was still added as
    # the hedge and extrapolated a level jump into an absurd total.
    monkeypatch.setattr(stats, "cross_validate", cv(3.0))
    fc = stats.forecast("x", s, horizon=365, n_paths=300)
    assert fc.models_used == ["damped-trend ETS"]


def test_level_shifts_forecast_the_current_level():
    # Synthetic level-shift shape: idle, a busy stretch, then a much lower level.
    idx = pd.date_range(end=END, periods=364, freq="D")
    rng = np.random.default_rng(1)
    v = np.zeros(364)
    v[100:300] = 2e5 * np.exp(rng.normal(0, 0.2, 200))
    v[300:] = 6e3 * np.exp(rng.normal(0, 0.2, 64))
    s = pd.Series(v, index=idx)
    assert stats.last_regime_start(np.log1p(v)) in range(295, 306)
    fc = stats.forecast("x", s, n_paths=800)
    run = s.iloc[-28:].mean() * 365
    assert 0.5 < fc.total_next["p50"] / run < 2.0
    assert fc.total_next["p90"] / run < 5.0
    assert any("Level shift detected" in n for n in fc.notes)


def test_smooth_growth_is_not_split_into_regimes():
    for g in (0.4, 1.0, -0.3):
        s = synth.series(365, level=1e5, annual_growth=g, end=END, seed=3, spike_rate=0)
        assert stats.last_regime_start(np.log1p(s.to_numpy())) == 0, g


def test_no_winner_falls_back_to_recent_level_not_random_walk(monkeypatch):
    s = synth.series(120, level=1e4, annual_growth=0.0, end=END, seed=4)
    monkeypatch.setattr(
        stats,
        "cross_validate",
        lambda y, observed=None: {
            "seasonal naive": 1.0,
            "recent level": 2.0,
            "damped-trend ETS": 2.0,
            "robust trend": 2.0,
        },
    )
    fc = stats.forecast("x", s, n_paths=600)
    assert fc.models_used == ["recent level"]
    assert fc.total_next["p90"] / (s.iloc[-28:].mean() * 365) < 3.0


def test_model_running_past_the_cap_is_dropped(monkeypatch):
    # Regression: one model's paths ran far past anything observed and dominated the
    # total; such a model must be dropped, not averaged in.
    s = synth.series(120, level=1e4, annual_growth=0.0, end=END, seed=6)

    class Runaway(stats.DampedETS):
        def paths(self, h, n, rng):
            return np.full((n, h), np.log1p(s.max()) + 10.0)  # far above the cap

    monkeypatch.setattr(stats, "DampedETS", Runaway)
    monkeypatch.setattr(
        stats, "MODELS", (stats.SeasonalNaive, stats.BootstrapMean, Runaway, stats.RobustTrend)
    )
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
    fc = stats.forecast("x", s, n_paths=400)
    assert "damped-trend ETS" not in fc.models_used
    assert any("left out" in n for n in fc.notes)
    assert fc.total_next["p90"] / (s.iloc[-28:].mean() * 365) < 3.0


def test_fit_start_marks_the_regime():
    idx = pd.date_range(end=END, periods=200, freq="D")
    v = np.r_[np.zeros(100), np.full(100, 5e4)] * np.exp(
        np.random.default_rng(2).normal(0, 0.1, 200)
    )
    fc = stats.forecast("x", pd.Series(v, index=idx), horizon=30, n_paths=300)
    assert fc.fit_start == idx[100] or abs((fc.fit_start - idx[100]).days) <= 3


@pytest.mark.parametrize("phase", range(7))
def test_weekly_on_off_cycle_is_not_a_level_shift(phase):
    # Three idle days and four active days every week, in every phase.
    rng = np.random.default_rng(phase)
    days = np.arange(phase, phase + 180)
    v = np.where(days % 7 < 4, 5e3 * np.exp(rng.normal(0, 0.1, 180)), 0.0)
    assert stats.last_regime_start(np.log1p(v)) == 0


@pytest.mark.parametrize("growth", [0.4, 1.0, 2.0, 3.0, -0.6])
def test_steady_ramp_over_two_years_is_not_split(growth):
    # The local step test must not cut steep smooth growth. Seeds 10 and 14 at +200%
    # were split before the local size rule.
    for seed in range(20):
        s = synth.series(730, level=1e4, annual_growth=growth, end=END, seed=seed, spike_rate=0)
        assert stats.last_regime_start(np.log1p(s.to_numpy())) == 0, seed


def test_two_steps_find_the_latest():
    rng = np.random.default_rng(3)
    v = np.r_[np.full(80, 1e3), np.full(80, 1e5), np.full(60, 3e3)] * np.exp(
        rng.normal(0, 0.15, 220)
    )
    assert abs(stats.last_regime_start(np.log1p(v)) - 160) <= 4


def test_cv_models_train_only_on_each_folds_regime(monkeypatch):
    # Step at day 60, long before the folds: each fold's model must train on the rows
    # after the step in its own prefix, not the whole prefix.
    rng = np.random.default_rng(5)
    y = np.log1p(np.r_[np.full(60, 1e2), np.full(160, 1e5)] * np.exp(rng.normal(0, 0.1, 220)))
    lengths = []

    class Recorder(stats.BootstrapMean):
        def __init__(self, train):
            lengths.append((len(train), float(np.min(train))))
            super().__init__(train)

    monkeypatch.setattr(stats, "MODELS", (stats.SeasonalNaive, Recorder))
    stats.cross_validate(y)
    h = 28
    cuts = [220 - k * h for k in range(4, 0, -1)]
    assert [n for n, _ in lengths] == [c - 60 for c in cuts]
    assert all(lo > np.log1p(1e3) for _, lo in lengths)  # no pre-step rows


def test_cv_window_never_sees_a_step_inside_the_holdout():
    rng = np.random.default_rng(5)
    v = np.r_[np.full(150, 1e3), np.full(30, 1e5)] * np.exp(rng.normal(0, 0.1, 180))
    y = np.log1p(v)
    lengths = []

    class Recorder(stats.BootstrapMean):
        def __init__(self, train):
            lengths.append(len(train))
            super().__init__(train)

    import unittest.mock as um

    with um.patch.object(stats, "MODELS", (stats.SeasonalNaive, Recorder)):
        stats.cross_validate(y)
    # Each fold trains on its full prefix: the step at 150 lies in held-out days.
    h = int(min(28, max(7, 180 // 5)))
    assert lengths == [180 - k * h for k in range(4, 0, -1) if 180 - k * h >= 21]


def test_sparse_modeled_window_is_not_forecast():
    # Dense year, then a recent shift into a window with two observations.
    idx = pd.date_range(end=END, periods=400, freq="D")
    v = pd.Series(np.r_[np.full(372, 1e5), np.full(28, 1e3)], index=idx)
    v.iloc[-26:] = np.nan
    fc = stats.forecast("x", v, horizon=30, n_paths=200)
    assert fc.tier == "none" and len(fc.dates) == 0


def _flat(level, n=120):
    idx = pd.date_range(end=END, periods=n, freq="D")
    return pd.Series(np.full(n, float(level)), index=idx)


@pytest.mark.parametrize("factor,kept", [(9.0, True), (11.0, False)])
def test_cap_is_ten_times_the_highest_day_in_usage_units(monkeypatch, factor, kept):
    s = _flat(1e3)

    class Fixed(stats.BootstrapMean):
        def paths(self, h, n, rng):
            return np.full((n, h), np.log1p(factor * 1e3))

    monkeypatch.setattr(stats, "BootstrapMean", Fixed)
    monkeypatch.setattr(
        stats, "MODELS", (stats.SeasonalNaive, Fixed, stats.DampedETS, stats.RobustTrend)
    )
    monkeypatch.setattr(
        stats,
        "cross_validate",
        lambda y, observed=None: {
            "seasonal naive": 1.0,
            "recent level": 0.5,
            "damped-trend ETS": 2.0,
            "robust trend": 2.0,
        },
    )
    fc = stats.forecast("x", s, horizon=30, n_paths=200)
    assert (fc.models_used == ["recent level"]) is kept
    if not kept:
        assert fc.tier == "none"  # nothing within the guardrails: no forecast at all


@pytest.mark.parametrize("share,kept", [(0.04, True), (0.06, False)])
def test_drop_threshold_is_five_percent_of_days(monkeypatch, share, kept):
    s = _flat(1e3)

    class Partly(stats.BootstrapMean):
        def paths(self, h, n, rng):
            p = np.full((n, h), np.log1p(1e3))
            p[:, : int(round(share * h))] = np.log1p(100 * 1e3)
            return p

    monkeypatch.setattr(stats, "BootstrapMean", Partly)
    monkeypatch.setattr(
        stats, "MODELS", (stats.SeasonalNaive, Partly, stats.DampedETS, stats.RobustTrend)
    )
    monkeypatch.setattr(
        stats,
        "cross_validate",
        lambda y, observed=None: {
            "seasonal naive": 1.0,
            "recent level": 0.5,
            "damped-trend ETS": 2.0,
            "robust trend": 2.0,
        },
    )
    fc = stats.forecast("x", s, horizon=100, n_paths=200)
    assert (fc.models_used == ["recent level"]) is kept


@pytest.mark.parametrize("phase", range(7))
def test_weekly_median_is_flat_for_an_on_off_cycle(phase):
    # Partial windows at the edges used to dip, which (without the line rule) split a
    # 42-day 3-idle/4-active series at day 21.
    d = np.arange(phase, phase + 42)
    z = stats._weekly_median(np.log1p(np.where(d % 7 < 4, 5e3, 0.0)))
    assert np.ptp(z) == 0


def test_staircase_of_two_upward_steps_finds_the_last():
    # Over the whole span one line beats any single split; the local check must not.
    rng = np.random.default_rng(4)
    z = np.r_[np.zeros(60), np.full(60, 2.0), np.full(60, 4.0)] + rng.normal(0, 0.1, 180)
    assert abs(stats.last_regime_start(z) - 120) <= 4


def test_cap_holds_in_usage_units_for_a_one_unit_peak(monkeypatch):
    # With a peak of 1 the old log-space cap allowed 19 (10 * max + 9), not 10.
    idx = pd.date_range(end=END, periods=120, freq="D")
    s = pd.Series(np.ones(120), index=idx)

    class Fifteen(stats.BootstrapMean):
        def paths(self, h, n, rng):
            return np.full((n, h), np.log1p(15.0))

    monkeypatch.setattr(stats, "BootstrapMean", Fifteen)
    monkeypatch.setattr(
        stats, "MODELS", (stats.SeasonalNaive, Fifteen, stats.DampedETS, stats.RobustTrend)
    )
    monkeypatch.setattr(
        stats,
        "cross_validate",
        lambda y, observed=None: {
            "seasonal naive": 1.0,
            "recent level": 0.5,
            "damped-trend ETS": 2.0,
            "robust trend": 2.0,
        },
    )
    fc = stats.forecast("x", s, horizon=30, n_paths=100)
    assert fc.tier == "none" and fc.cv_mase  # rejected, but CV evidence kept


def test_clear_late_jump_after_a_long_ramp_is_found():
    # The best-gain split falls inside the ramp and is (rightly) vetoed; the search
    # must go on to the clear jump at day 700.
    t = np.arange(730)
    z = 0.004 * t + 1.3 * (t >= 700) + np.random.default_rng(6).normal(0, 0.05, 730)
    assert abs(stats.last_regime_start(z) - 700) <= 3


@pytest.mark.parametrize("size", [1.4, 1.6, 2.3])  # about 4x, 5x, 10x
def test_clear_steps_are_found_under_heavy_noise(size):
    for seed in range(15):
        z = np.r_[np.zeros(90), np.full(90, size)] + np.random.default_rng(seed).normal(
            0, 0.25, 180
        )
        assert abs(stats.last_regime_start(z) - 90) <= 5, seed


def test_large_late_jump_is_found_behind_a_higher_gain_small_gap():
    # Highest gain: the split at day 200 (gap 0.73, under the threshold). The clear
    # jump at day 378 has a larger gap (1.52) but a smaller gain (it is near the edge).
    # The search must skip the former and keep looking, not stop.
    t = np.arange(400)
    rng = np.random.default_rng(7)
    z = np.where(t < 200, 0.0, 0.6) + 1.2 * (t >= 378) + rng.normal(0, 0.03, 400)
    assert abs(stats.last_regime_start(z) - 378) <= 3


def test_jump_against_an_opposing_slope_is_measured_in_full():
    # A 4x upward jump on a declining baseline: comparing the two sides' means would
    # see only part of it. The local line-plus-step fit measures the whole jump.
    t = np.arange(300, dtype=float)
    z = 10 - 0.02 * t + 1.4 * (t >= 200)
    assert abs(stats.last_regime_start(z) - 200) <= 3


def test_jump_hidden_from_the_whole_segment_gap_by_a_slope_is_found():
    # Every whole-segment mean gap stays under the threshold, but the 6x jump at day
    # 200 is clear once the local trend is removed.
    t = np.arange(400, dtype=float)
    z = 10 - 0.009 * t + 1.8 * (t >= 200)
    assert abs(stats.last_regime_start(z) - 200) <= 3
