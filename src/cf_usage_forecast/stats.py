"""Trend tests and 12-month forecasts for daily usage series.

Method (see README, "Statistical method"):
1. Work on log1p(value): usage grows multiplicatively and its noise scales with level.
2. Flag outliers with a weekday-aware Hampel filter and replace them by the expected
   value for fitting only; they stay visible on charts and return in the simulation as
   jumps at the historical rate and size.
3. Candidate models, each able to simulate future paths:
   - seasonal naive (weekly random walk): the benchmark
   - bootstrap of the recent level (no trend; drift sized by the slope uncertainty)
   - ETS(A, Ad, A) with a damped trend and weekly seasonality (statsmodels)
   - robust trend: Theil-Sen slope + weekday profile + block-bootstrap residuals,
     with the slope drawn from its confidence interval
4. Rolling-origin cross-validation scores each model by MASE. Models that beat the
   seasonal naive benchmark and score within 5% of the best join an equal-weight
   combination (paths pooled); if none beats it, the benchmark is used. Combining
   forecasts is more robust than picking one winner, especially on short histories.
5. Intervals and 12-month totals come from the simulated paths, so they keep the
   correlation between days (adding daily quantiles would understate the spread).
6. Trend significance: Mann-Kendall (Kendall tau vs time) and a Theil-Sen growth
   rate on weekly totals, which removes the weekday cycle and most autocorrelation.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import stats as sps

SEASON = 7
MIN_DAYS = 28  # below this, no forecast: not even four weekly cycles
MIN_WEEKS = 13  # trend test needs a quarter of full weeks: annualizing less is noise
MIN_OBSERVED_SHARE = 0.8  # a span mostly filled in is not history
COMBINE_WITHIN = 1.05  # combine models whose CV MASE is within 5% of the best
LONG_HEDGE = True
HEDGE_WITHIN = 1.25  # the long-horizon trend hedge must score within 25% of the best
MIN_SEGMENT = 21  # shortest level regime the shift detector will split off
SHIFT_MIN = 1.0  # smallest level shift that counts, in log units (a factor of e, ~2.7x)
CAP_FACTOR = 10.0  # simulated days are capped at this multiple of the highest observed day
MAX_CAPPED = 0.05  # a model with more of its simulated days at the cap is dropped
LOCAL_STEP_MARGIN = 0.35  # around a break, line+step must leave < 35% of a line's error
HORIZON = 365


@dataclass
class Trend:
    """Result of the trend test on weekly totals."""

    weeks: int
    annual_growth: float | None  # Theil-Sen on log weekly totals, annualized
    growth_lo: float | None
    growth_hi: float | None
    tau: float | None
    p_value: float | None


@dataclass
class Forecast:
    """A metric's forecast: daily quantiles, 12-month totals, and how it was made."""

    metric: str
    history_days: int
    zero_share: float
    outliers: pd.Series  # bool, aligned to history
    fitted_history: pd.Series  # cleaned values used for fitting
    models_used: list[str]
    cv_mase: dict[str, float]
    dates: pd.DatetimeIndex
    median: np.ndarray
    lo80: np.ndarray
    hi80: np.ndarray
    lo95: np.ndarray
    hi95: np.ndarray
    total_next: dict[str, float] = field(default_factory=dict)  # flow: P2.5/P10/P50/P90/P97.5
    # Quantiles of each path's trailing 7-day mean (rows: p2.5, p10, p50, p90, p97.5), for
    # charts: daily bands swing with the weekday cycle and hide the trend.
    weekly_bands: np.ndarray | None = None
    observed_days: int = 0
    fit_start: pd.Timestamp | None = None  # first day of the modeled level regime
    trailing_total: float | None = None
    trailing_days: int = 0
    tier: str = ""
    notes: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- cleaning


def hampel(y: np.ndarray, k: float = 3.5) -> tuple[np.ndarray, np.ndarray]:
    """Weekday-aware Hampel filter. Returns (cleaned, is_outlier).

    Level = centered 7-day rolling median (one of each weekday). The weekday effect is
    the median residual per weekday. What is left is compared with a robust scale
    (rolling 28-day MAD, floored by the series-wide MAD). Without the weekday step a
    normal weekend dip gets flagged, and removing ordinary noise would make every
    interval too narrow.
    """
    s = pd.Series(y)
    level = s.rolling(SEASON, center=True, min_periods=1).median()
    r = s - level
    dow = np.arange(len(y)) % SEASON
    effect = r.groupby(dow).transform("median")
    z = r - effect
    mad = z.abs().rolling(4 * SEASON, center=True, min_periods=SEASON).median()
    floor = float(np.median(np.abs(z - np.median(z))))
    scale = 1.4826 * np.maximum(mad.fillna(floor).to_numpy(), floor)
    out = np.abs(z.to_numpy()) > k * np.where(scale > 0, scale, 1e-9)
    cleaned = np.where(out, (level + effect).to_numpy(), y)
    return cleaned, out


def _weekly_median(y: np.ndarray) -> np.ndarray:
    """Centered 7-day rolling median over complete weeks only; the first and last three
    days take the nearest complete week. Partial edge windows would read an ordinary
    weekly on/off cycle as a level change."""
    z = pd.Series(y).rolling(SEASON, center=True, min_periods=SEASON).median()
    return z.bfill().ffill().to_numpy()


def _is_step(z: np.ndarray, k: int, threshold: float) -> bool:
    """Is there a real step at k? Within MIN_SEGMENT days either side of k, fit
    z = a + b*t + c*[t >= k] (a line plus a step). The step c, measured with the local
    trend removed, must reach `threshold`, and adding it must clearly reduce the error
    of the line alone. On a ramp c is near zero; against an opposing slope the jump is
    still measured in full, which comparing the two sides' means would understate."""
    a, b = max(0, k - MIN_SEGMENT), min(len(z), k + MIN_SEGMENT)
    w = z[a:b]
    t = np.arange(len(w), dtype=float)
    line = np.column_stack([np.ones_like(t), t])
    full = np.column_stack([line, (t >= k - a).astype(float)])
    coef, *_ = np.linalg.lstsq(full, w, rcond=None)
    if abs(coef[2]) < threshold:
        return False
    sse_step = float(((w - full @ coef) ** 2).sum())
    lc, *_ = np.linalg.lstsq(line, w, rcond=None)
    sse_line = float(((w - line @ lc) ** 2).sum())
    # A real step leaves a line many times the error of line-plus-step; on a smooth
    # ramp the two are close and noise decides, so demand a clear margin.
    return sse_step < LOCAL_STEP_MARGIN * sse_line


def last_regime_start(y: np.ndarray) -> int:
    """Index where the current level regime begins (0 if no level shift).

    Usage often jumps between levels (a demo starts, a test ends, traffic moves) rather
    than trending. A trend model fitted across such a jump extrapolates the jump as
    growth. Binary segmentation on the weekly rolling median (robust to single spikes
    and to the weekday cycle): try split points (both sides MIN_SEGMENT days or more) in
    order of how well two means separate the segment, and take the first that _is_step
    accepts, a local line-plus-step fit with a step of at least SHIFT_MIN log units and
    3 robust noise SDs. Judging the step locally keeps a steady ramp from being cut into
    steps, finds staircases (where one line can beat any single split overall) and
    jumps against a slope (which can hide them from whole-segment means). Then keep
    looking inside the later part.
    """
    if len(y) < 2 * MIN_SEGMENT:
        return 0
    z = _weekly_median(y)
    r = y - z
    noise = 1.4826 * float(np.median(np.abs(r - np.median(r))))
    threshold = max(SHIFT_MIN, 3 * noise)
    start = 0
    while len(z) - start >= 2 * MIN_SEGMENT:
        seg = z[start:]
        n = len(seg)
        c = np.cumsum(seg)
        k = np.arange(MIN_SEGMENT, n - MIN_SEGMENT + 1)
        m1 = c[k - 1] / k
        m2 = (c[-1] - c[k - 1]) / (n - k)
        gain = k * (n - k) / n * (m1 - m2) ** 2
        # Try splits in order of how well two means separate the segment, and take the
        # first that is a real step by the local test, which measures the step with the
        # local trend removed. No gate on the raw whole-segment gap: a slope against the
        # jump can shrink that gap below the threshold for every split, and the order
        # only decides which real step is taken first.
        found = None
        for i in np.argsort(gain)[::-1]:
            if _is_step(seg, int(k[i]), threshold):
                found = int(k[i])
                break
        if found is None:
            break
        start += found
    return start


def fit_window(y_raw: np.ndarray) -> tuple[int, int]:
    """(start of the modeled window, detected shift or 0). The window is the current
    regime, widened to MIN_DAYS when the shift is more recent than that."""
    detected = last_regime_start(y_raw)
    start = detected
    if detected and len(y_raw) - detected < MIN_DAYS:
        start = max(0, len(y_raw) - MIN_DAYS)
    return start, detected


# ---------------------------------------------------------------- models
# Each model: fit(y) -> object with .point(h) and .paths(h, n, rng) on the log1p scale.


class SeasonalNaive:
    """Benchmark: each future day repeats the same weekday of the last week.

    Used to score the other models in cross-validation; not used to simulate a
    year, because as a random walk it compounds every past swing.
    """

    name = "seasonal naive"

    def __init__(self, y: np.ndarray):
        self.y = y
        d = y[SEASON:] - y[:-SEASON]
        self.diffs = d - d.mean() if len(d) else np.zeros(1)

    def point(self, h: int) -> np.ndarray:
        """Point forecast: repeat the last 7 days."""
        last = self.y[-SEASON:]
        return np.array([last[i % SEASON] for i in range(h)])

    def paths(self, h: int, n: int, rng: np.random.Generator) -> np.ndarray:
        """Simulated paths: a weekly random walk with bootstrapped weekly changes."""
        out = np.empty((n, h))
        hist = np.tile(self.y[-SEASON:], (n, 1))
        for i in range(h):
            v = hist[:, i % SEASON] + rng.choice(self.diffs, size=n)
            out[:, i] = v
            hist[:, i % SEASON] = v
        return out


class BootstrapMean:
    """No trend: future days resemble recent days (weekday profile kept)."""

    name = "recent level"

    def __init__(self, y: np.ndarray, recent: int = 56):
        self.r = y[-min(recent, len(y)) :]
        n = len(self.r)
        self.dow = (np.arange(len(y) - n, len(y))) % SEASON
        self.end_dow = len(y) % SEASON
        # The point forecast assumes no trend, but the data cannot rule one out. Paths get a
        # zero-centered drift whose spread is the Theil-Sen slope uncertainty, so the
        # intervals stay as wide as the trend test says they should be.
        _, _, lo, hi = sps.theilslopes(y, np.arange(len(y)), 0.95)
        self.drift_sd = (hi - lo) / 3.92

    def point(self, h: int) -> np.ndarray:
        """Point forecast: the median of recent days with the same weekday."""
        prof = {d: np.median(self.r[self.dow == d]) for d in range(SEASON)}
        return np.array([prof[(self.end_dow + i) % SEASON] for i in range(h)])

    def paths(self, h: int, n: int, rng: np.random.Generator) -> np.ndarray:
        """Simulated paths: resample recent same-weekday values, then add level and
        drift uncertainty.
        """
        out = np.empty((n, h))
        for i in range(h):
            pool = self.r[self.dow == (self.end_dow + i) % SEASON]
            out[:, i] = rng.choice(pool, size=n)
        # Level uncertainty: shift each path by a bootstrap draw of the mean error.
        shift = rng.choice(self.r, size=(n, len(self.r))).mean(axis=1) - self.r.mean()
        drift = rng.normal(0.0, self.drift_sd, size=n)[:, None] * np.arange(1, h + 1)
        return out + shift[:, None] + drift


class DampedETS:
    """Exponential smoothing with a damped trend and weekly seasonality (statsmodels)."""

    name = "damped-trend ETS"

    def __init__(self, y: np.ndarray):
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.res = ETSModel(
                y,
                error="add",
                trend="add",
                damped_trend=True,
                seasonal="add",
                seasonal_periods=SEASON,
            ).fit(disp=False, maxiter=2000)
        if not self.res.mle_retvals.get("converged", True):
            raise RuntimeError("ETS fit did not converge")

    def point(self, h: int) -> np.ndarray:
        """Point forecast from the fitted model."""
        return np.asarray(self.res.forecast(h))

    def paths(self, h: int, n: int, rng: np.random.Generator) -> np.ndarray:
        """Simulated paths with bootstrapped residuals, shape (n, h)."""
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            # Bootstrap the fitted residuals rather than assume normal errors.
            sim = self.res.simulate(
                h,
                anchor="end",
                repetitions=n,
                random_errors="bootstrap",
                rng=np.random.default_rng(int(rng.integers(2**31))),
            )
        return np.asarray(sim).T  # (n, h)


class RobustTrend:
    """Straight-line trend fitted with Theil-Sen (robust to outliers) plus a weekday profile."""

    name = "robust trend"

    def __init__(self, y: np.ndarray):
        t = np.arange(len(y))
        slope, _, lo, hi = sps.theilslopes(y, t, 0.95)
        # Pivot the line at the middle of the history, where its level is best known, so
        # slope uncertainty grows with distance from the data, not from day 0.
        self.tc = float(np.median(t))
        self.level = float(np.median(y - slope * (t - self.tc)))
        resid = y - (self.level + slope * (t - self.tc))
        self.prof = np.array([np.median(resid[t % SEASON == d]) for d in range(SEASON)])
        self.resid = resid - self.prof[t % SEASON]
        # Normal approximation fitted to the Theil-Sen 95% interval.
        self.slope, self.sd = slope, (hi - lo) / 3.92
        self.n = len(y)

    def _det(self, h: int, slope: float) -> np.ndarray:
        """The deterministic line plus weekday profile for the next h days."""
        t = np.arange(self.n, self.n + h)
        return self.level + slope * (t - self.tc) + self.prof[t % SEASON]

    def point(self, h: int) -> np.ndarray:
        """Point forecast: the fitted line continued."""
        return self._det(h, self.slope)

    def paths(self, h: int, n: int, rng: np.random.Generator) -> np.ndarray:
        """Simulated paths: slope drawn from its uncertainty plus block-bootstrapped
        residuals.
        """
        slopes = rng.normal(self.slope, self.sd, size=n)
        base = np.stack([self._det(h, s) for s in slopes])
        # Moving-block bootstrap (one-week blocks) keeps short-range autocorrelation.
        nb = -(-h // SEASON)
        starts = rng.integers(0, max(1, len(self.resid) - SEASON + 1), size=(n, nb))
        idx = (starts[:, :, None] + np.arange(SEASON)).reshape(n, -1)[:, :h]
        return base + self.resid[np.clip(idx, 0, len(self.resid) - 1)]


MODELS = (SeasonalNaive, BootstrapMean, DampedETS, RobustTrend)


def mase(actual: np.ndarray, pred: np.ndarray, train: np.ndarray) -> float:
    """Mean absolute scaled error: forecast error divided by the error of a naive
    weekly forecast on the training data. Below 1 beats that naive forecast.
    """
    scale = np.mean(np.abs(train[SEASON:] - train[:-SEASON]))
    if not np.isfinite(scale) or scale == 0:
        scale = np.mean(np.abs(np.diff(train))) or 1e-9
    return float(np.mean(np.abs(actual - pred)) / scale)


def cross_validate(
    y_raw: np.ndarray, folds: int = 4, observed: np.ndarray | None = None
) -> dict[str, float]:
    """Rolling-origin CV on the log scale. Returns mean MASE per model name.

    Outlier cleaning runs inside each training fold (the Hampel window is centered, so
    cleaning the whole series first would let held-out days shape the training data),
    and so does level-shift detection, which picks each fold's training window.
    Holdouts are scored as observed, spikes included; imputed (missing) days are not
    scored.
    """
    if observed is None:
        observed = np.ones(len(y_raw), dtype=bool)
    h = int(min(28, max(SEASON, len(y_raw) // 5)))
    scores: dict[str, list[float]] = {m.name: [] for m in MODELS}
    for k in range(folds, 0, -1):
        cut = len(y_raw) - k * h
        if cut < 3 * SEASON:
            continue
        # Regime detection sees only the training prefix: choosing the window with the
        # full series would let held-out days decide which rows train the model.
        prefix = y_raw[:cut]
        train, _ = hampel(prefix[fit_window(prefix)[0] :])
        test = y_raw[cut : cut + h]
        keep = observed[cut : cut + h]
        if not keep.any():
            continue
        for M in MODELS:
            try:
                pred = M(train).point(len(test))
                scores[M.name].append(mase(test[keep], pred[keep], train))
            except Exception:  # a model that cannot fit this fold just loses the fold
                scores[M.name].append(np.inf)
    return {k: float(np.mean(v)) for k, v in scores.items() if v}


# ---------------------------------------------------------------- trend test


def trend_test(values: pd.Series) -> Trend:
    """Is the metric trending? Mann-Kendall p-value and Theil-Sen annual growth,
    both on full weekly totals.
    """
    weekly = values.resample("W-SUN").agg(["sum", "count"])
    weekly = weekly[weekly["count"] == 7]["sum"]  # full weeks only
    # Under a quarter of weekly points, an annualized slope says nothing useful.
    if len(weekly) < MIN_WEEKS or (weekly <= 0).all():
        return Trend(len(weekly), None, None, None, None, None)
    w = np.log1p(weekly.to_numpy())
    # Elapsed weeks, not positions: a dropped partial week must not compress time.
    t = ((weekly.index - weekly.index[0]).days / 7).to_numpy(dtype=float)
    slope, _, lo, hi = sps.theilslopes(w, t, 0.95)
    tau, p = sps.kendalltau(t, w)
    g = lambda s: float(np.expm1(s * 52))  # noqa: E731
    return Trend(len(w), g(slope), g(lo), g(hi), float(tau), float(p))


# ---------------------------------------------------------------- forecast


def tier_for(days: int) -> str:
    """Confidence label from the number of observed days in the modeled window."""
    if days < MIN_DAYS:
        return "none"
    if days < 90:
        return "low"
    if days < 365:
        return "moderate"
    return "good"


def _no_forecast(metric, s, days, zero_share, n_obs, start, notes, horizon, out, y, cv=None):
    """A Forecast with no future values, for when forecasting would be misleading."""
    dates = pd.date_range(s.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    empty = np.array([])
    return Forecast(
        metric,
        days,
        zero_share,
        pd.Series(out, index=s.index),
        pd.Series(np.expm1(y), index=s.index),
        [],
        cv or {},
        dates[:0],
        empty,
        empty,
        empty,
        empty,
        empty,
        tier="none",
        observed_days=n_obs,
        fit_start=s.index[start],
        notes=notes,
    )


def forecast(
    metric: str,
    s: pd.Series,
    *,
    kind: str = "flow",
    horizon: int = HORIZON,
    n_paths: int = 2000,
    seed: int = 7,
) -> Forecast:
    """Forecast one metric `horizon` days ahead.

    Steps: clean the series, find the current level regime, cross-validate the
    models, combine the ones that win, simulate futures, apply the guardrail, and
    summarize the simulated paths as quantiles and totals. `kind` is "flow" (adds up
    over days, gets a 12-month total) or "level" (a point-in-time value).
    """
    s = s.astype(float).sort_index()
    s = s.asfreq("D")  # calendar grid: model positions are days, so gaps must be rows
    observed = s.notna().to_numpy()
    if s.isna().any():
        # Carry the last observation forward: unlike interpolation it uses no later day,
        # so cross-validation folds stay clean. Imputed days are not scored.
        s = s.ffill().bfill()
    days = len(s)
    y_raw = np.log1p(np.clip(s.to_numpy(), 0, None))
    zero_share = float((s <= 0).mean())
    n_obs = int(observed.sum())
    notes: list[str] = []
    if n_obs < days:
        notes.append(f"{n_obs} of {days} days observed; gaps filled with the last value.")
    y, out = hampel(y_raw)  # whole history: chart flags and the overview index

    start, detected = (0, 0) if days < MIN_DAYS else fit_window(y_raw)
    if detected:
        notes.append(f"Level shift detected on {s.index[detected].date()}.")
        if start != detected:
            notes.append(
                f"The shift is under {MIN_DAYS} days old; the forecast uses the "
                f"last {MIN_DAYS} days and may lag the change."
            )
    fit_days = days - start
    fit_obs = int(observed[start:].sum())
    if start:
        notes.append(
            f"Only data since {s.index[start].date()} ({fit_days} days) is used "
            "to forecast and to test the trend."
        )
    # Coverage gates apply to the window actually modeled, not the whole history.
    tier = tier_for(fit_obs)
    if tier == "none" or fit_obs < MIN_OBSERVED_SHARE * fit_days:
        notes.append(
            f"{fit_obs} observed days in the modeled window; at least {MIN_DAYS} "
            f"(and {MIN_OBSERVED_SHARE:.0%} of the window) are needed to forecast."
        )
        return _no_forecast(metric, s, days, zero_share, n_obs, start, notes, horizon, out, y)
    if np.ptp(y_raw[start:]) == 0:
        notes.append("Series is constant; forecast repeats it.")
    yr = y_raw[start:]
    y_fit, out_fit = hampel(yr)
    if out.any():
        notes.append(
            f"{int(out.sum())} outlier day(s) flagged on the chart (Hampel, k=3.5); "
            f"{int(out_fit.sum())} in the modeled window are removed for fitting and "
            "simulated as jumps."
        )
    if zero_share > 0.3:
        notes.append(
            f"{zero_share:.0%} of days are zero (intermittent use); "
            "treat the forecast as a rough rate, not a daily prediction."
        )
    if fit_days < 365:
        notes.append(
            "Less than a year of modeled history: yearly seasonality cannot be "
            f"estimated, and the forecast extrapolates {horizon / fit_days:.1f}x "
            "that span."
        )

    cv = cross_validate(y_raw, observed=observed)
    bench = cv.get(SeasonalNaive.name, np.inf)
    beat = {m: cv[m.name] for m in MODELS[1:] if cv.get(m.name, np.inf) < bench}
    best = min(beat.values(), default=np.inf)
    chosen = [m for m, v in beat.items() if v <= best * COMBINE_WITHIN]
    # CV checks at most 28 days ahead, so it cannot tell a damped trend from a lasting
    # one over a year. When the horizon is longer than the modeled window and the robust
    # trend is competitive, pool it as a hedge (its slope uncertainty widens the bands).
    rt_ok = cv.get(RobustTrend.name, np.inf) <= HEDGE_WITHIN * best
    if chosen and horizon > fit_days and RobustTrend not in chosen and LONG_HEDGE and rt_ok:
        chosen.append(RobustTrend)
        notes.append(
            "Horizon exceeds history: robust trend added to the combination as a "
            "hedge, because cross-validation cannot test year-long trend persistence."
        )
    if not chosen:
        # The weekly random walk is a fair short-range benchmark, but simulated a year
        # ahead it compounds every historical swing. Fall back to the recent level.
        chosen = [BootstrapMean]
        notes.append(
            "No model beat the seasonal naive benchmark in cross-validation; "
            "the forecast falls back to the recent level (no trend)."
        )

    rng = np.random.default_rng(seed)
    # Guardrail, in usage units: no simulated day above CAP_FACTOR x the highest day in
    # the modeled window. Checked on each model's final paths, spikes included.
    cap = float(np.log1p(CAP_FACTOR * np.expm1(yr.max())))
    jump_rate = (out_fit.sum() + 0.5) / (len(out_fit) + 1) if out_fit.any() else 0.0
    jumps = (yr - y_fit)[out_fit]

    def simulate(M, n):
        """Simulate n future paths from model M, with spikes added back as jumps."""
        p = M(y_fit).paths(horizon, n, rng)
        # Outliers were removed for fitting, but spikes (attacks, launches, batch jobs)
        # will happen again: each future day jumps with the Jeffreys estimate of the
        # historical rate, (k + 0.5) / (n + 1), by a size drawn from historical spikes.
        if jump_rate:
            hit = rng.random(p.shape) < jump_rate
            p = p + hit * rng.choice(jumps, size=p.shape)
        return p

    def accept(M, p):
        """Keep a model's paths only if they are finite and stay within the cap."""
        if not np.isfinite(p).all():
            notes.append(f"{M.name} produced non-finite paths; left out.")
            return False
        over = float(np.mean(p > cap))
        if over > MAX_CAPPED:
            # The model runs past anything the data supports: extrapolation, not evidence.
            notes.append(
                f"{M.name} left out: {over:.0%} of its simulated days exceeded "
                f"{CAP_FACTOR:.0f}x the highest observed day."
            )
            return False
        return True

    per = n_paths // len(chosen)
    paths, used = [], []
    for M in chosen:
        try:
            p = simulate(M, per)
        except Exception as e:  # noqa: BLE001 - report and continue with the others
            notes.append(f"{M.name} failed to simulate ({type(e).__name__}); left out.")
            continue
        if accept(M, p):
            paths.append(p)
            used.append(M.name)
    if not paths and BootstrapMean not in chosen:
        notes.append("Every selected model was left out; trying the recent level.")
        try:
            p = simulate(BootstrapMean, n_paths)
            if accept(BootstrapMean, p):
                paths, used = [p], [BootstrapMean.name]
        except Exception as e:  # noqa: BLE001
            notes.append(f"recent level failed to simulate ({type(e).__name__}).")
    if not paths:
        notes.append("No model produced a forecast within the guardrails: not forecast.")
        return _no_forecast(metric, s, days, zero_share, n_obs, start, notes, horizon, out, y, cv)
    L = np.vstack(paths)
    capped = float(np.mean(cap < L))
    if capped > 0.01:
        notes.append(
            f"{capped:.1%} of simulated days hit the cap ({CAP_FACTOR:.0f}x the "
            "highest observed day): the upper range is unreliable."
        )
    P = np.clip(np.expm1(np.clip(L, None, cap)), 0, None)
    q = np.percentile(P, [2.5, 10, 50, 90, 97.5], axis=0)
    # Prepend the last 6 observed days so the first forecast weeks are full 7-day means.
    tail = np.tile(s.to_numpy()[-(SEASON - 1) :], (P.shape[0], 1))
    roll = pd.DataFrame(np.hstack([tail, P]).T).rolling(SEASON).mean().to_numpy()[SEASON - 1 :]
    wb = np.percentile(roll, [2.5, 10, 50, 90, 97.5], axis=1)
    dates = pd.date_range(s.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    fc = Forecast(
        metric,
        days,
        zero_share,
        pd.Series(out, index=s.index),
        pd.Series(np.expm1(y), index=s.index),
        used,
        cv,
        dates,
        q[2],
        q[1],
        q[3],
        q[0],
        q[4],
        tier=tier,
        observed_days=n_obs,
        fit_start=s.index[start],
        notes=notes,
        weekly_bands=wb,
    )
    if kind == "flow":
        totals = P.sum(axis=1)
        fc.total_next = dict(
            zip(
                ["p2.5", "p10", "p50", "p90", "p97.5"],
                np.percentile(totals, [2.5, 10, 50, 90, 97.5]).tolist(),
                strict=True,
            )
        )
        span = min(days, 365)
        fc.trailing_total = float(s.iloc[-span:].sum())
        fc.trailing_days = span
    return fc
