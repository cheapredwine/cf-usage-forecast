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
MIN_WEEKS = 8  # trend test needs at least this many full weeks
MIN_OBSERVED_SHARE = 0.8  # a span mostly filled in is not history
COMBINE_WITHIN = 1.05  # combine models whose CV MASE is within 5% of the best
LONG_HEDGE = True
HORIZON = 365


@dataclass
class Trend:
    weeks: int
    annual_growth: float | None  # Theil-Sen on log weekly totals, annualized
    growth_lo: float | None
    growth_hi: float | None
    tau: float | None
    p_value: float | None


@dataclass
class Forecast:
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


# ---------------------------------------------------------------- models
# Each model: fit(y) -> object with .point(h) and .paths(h, n, rng) on the log1p scale.


class SeasonalNaive:
    name = "seasonal naive"

    def __init__(self, y: np.ndarray):
        self.y = y
        d = y[SEASON:] - y[:-SEASON]
        self.diffs = d - d.mean() if len(d) else np.zeros(1)

    def point(self, h: int) -> np.ndarray:
        last = self.y[-SEASON:]
        return np.array([last[i % SEASON] for i in range(h)])

    def paths(self, h: int, n: int, rng: np.random.Generator) -> np.ndarray:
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
        prof = {d: np.median(self.r[self.dow == d]) for d in range(SEASON)}
        return np.array([prof[(self.end_dow + i) % SEASON] for i in range(h)])

    def paths(self, h: int, n: int, rng: np.random.Generator) -> np.ndarray:
        out = np.empty((n, h))
        for i in range(h):
            pool = self.r[self.dow == (self.end_dow + i) % SEASON]
            out[:, i] = rng.choice(pool, size=n)
        # Level uncertainty: shift each path by a bootstrap draw of the mean error.
        shift = rng.choice(self.r, size=(n, len(self.r))).mean(axis=1) - self.r.mean()
        drift = rng.normal(0.0, self.drift_sd, size=n)[:, None] * np.arange(1, h + 1)
        return out + shift[:, None] + drift


class DampedETS:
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
        return np.asarray(self.res.forecast(h))

    def paths(self, h: int, n: int, rng: np.random.Generator) -> np.ndarray:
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
        t = np.arange(self.n, self.n + h)
        return self.level + slope * (t - self.tc) + self.prof[t % SEASON]

    def point(self, h: int) -> np.ndarray:
        return self._det(h, self.slope)

    def paths(self, h: int, n: int, rng: np.random.Generator) -> np.ndarray:
        slopes = rng.normal(self.slope, self.sd, size=n)
        base = np.stack([self._det(h, s) for s in slopes])
        # Moving-block bootstrap (one-week blocks) keeps short-range autocorrelation.
        nb = -(-h // SEASON)
        starts = rng.integers(0, max(1, len(self.resid) - SEASON + 1), size=(n, nb))
        idx = (starts[:, :, None] + np.arange(SEASON)).reshape(n, -1)[:, :h]
        return base + self.resid[np.clip(idx, 0, len(self.resid) - 1)]


MODELS = (SeasonalNaive, BootstrapMean, DampedETS, RobustTrend)


def mase(actual: np.ndarray, pred: np.ndarray, train: np.ndarray) -> float:
    scale = np.mean(np.abs(train[SEASON:] - train[:-SEASON]))
    if not np.isfinite(scale) or scale == 0:
        scale = np.mean(np.abs(np.diff(train))) or 1e-9
    return float(np.mean(np.abs(actual - pred)) / scale)


def cross_validate(
    y_raw: np.ndarray, folds: int = 4, observed: np.ndarray | None = None
) -> dict[str, float]:
    """Rolling-origin CV on the log scale. Returns mean MASE per model name.

    Outlier cleaning runs inside each training fold (the Hampel window is centered, so
    cleaning the whole series first would let held-out days shape the training data).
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
        train, _ = hampel(y_raw[:cut])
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
    weekly = values.resample("W-SUN").agg(["sum", "count"])
    weekly = weekly[weekly["count"] == 7]["sum"]  # full weeks only
    # Under 8 weekly points the slope interval is too wide to say anything.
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
    if days < MIN_DAYS:
        return "none"
    if days < 90:
        return "low"
    if days < 365:
        return "moderate"
    return "good"


def forecast(
    metric: str,
    s: pd.Series,
    *,
    kind: str = "flow",
    horizon: int = HORIZON,
    n_paths: int = 2000,
    seed: int = 7,
) -> Forecast:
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
    # Confidence comes from observed days, not the span: filled days carry no information.
    tier = tier_for(n_obs)
    notes: list[str] = []
    if n_obs < days:
        notes.append(f"{n_obs} of {days} days observed; gaps filled with the last value.")
        if n_obs < MIN_OBSERVED_SHARE * days:
            tier = "none"
            notes.append(f"Under {MIN_OBSERVED_SHARE:.0%} of days observed: not forecast.")
    empty = np.array([])
    dates = pd.date_range(s.index[-1] + pd.Timedelta(days=1), periods=horizon, freq="D")
    if tier == "none":
        notes.append(
            f"{n_obs} observed days; at least {MIN_DAYS} (and {MIN_OBSERVED_SHARE:.0%} "
            "of the span) are needed to forecast."
        )
        return Forecast(
            metric,
            days,
            zero_share,
            pd.Series(False, index=s.index),
            s,
            [],
            {},
            dates[:0],
            empty,
            empty,
            empty,
            empty,
            empty,
            tier=tier,
            observed_days=n_obs,
            notes=notes,
        )
    if np.ptp(y_raw) == 0:
        notes.append("Series is constant; forecast repeats it.")
    y, out = hampel(y_raw)
    if out.any():
        notes.append(
            f"{int(out.sum())} outlier day(s) removed for fitting and modeled as jumps "
            "(Hampel, k=3.5)."
        )
    if zero_share > 0.3:
        notes.append(
            f"{zero_share:.0%} of days are zero (intermittent use); "
            "treat the forecast as a rough rate, not a daily prediction."
        )
    if days < 365:
        notes.append(
            "Less than a year of history: yearly seasonality cannot be estimated, and "
            f"the forecast extrapolates {horizon / days:.1f}x the observed span."
        )

    cv = cross_validate(y_raw, observed=observed)
    bench = cv.get(SeasonalNaive.name, np.inf)
    beat = {m: cv[m.name] for m in MODELS[1:] if cv.get(m.name, np.inf) < bench}
    best = min(beat.values(), default=np.inf)
    chosen = [m for m, v in beat.items() if v <= best * COMBINE_WITHIN]
    # CV checks at most 28 days ahead, so it cannot tell a damped trend from a lasting
    # one over a year. When the horizon is longer than the history, hedge by always
    # pooling the undamped robust trend (its slope uncertainty widens the bands).
    if chosen and horizon > days and RobustTrend not in chosen and LONG_HEDGE:
        chosen.append(RobustTrend)
        notes.append(
            "Horizon exceeds history: robust trend added to the combination as a "
            "hedge, because cross-validation cannot test year-long trend persistence."
        )
    if not chosen:
        chosen = [SeasonalNaive]
        notes.append("No model beat the seasonal naive benchmark in cross-validation.")
    rng = np.random.default_rng(seed)
    per = n_paths // len(chosen)
    paths = []
    used = []
    for M in chosen:
        try:
            p = M(y).paths(horizon, per, rng)
        except Exception as e:  # noqa: BLE001 - report and continue with the others
            notes.append(f"{M.name} failed to simulate ({type(e).__name__}); left out.")
            continue
        if np.isfinite(p).all():
            paths.append(p)
            used.append(M.name)
        else:
            notes.append(f"{M.name} produced non-finite paths; left out.")
    if not paths:
        p = SeasonalNaive(y).paths(horizon, n_paths, rng)
        paths, used = [p], [SeasonalNaive.name]
    L = np.vstack(paths)
    # Outliers were removed for fitting, but spikes (attacks, launches, batch jobs) will
    # happen again. Add them back as a jump process: each future day jumps with the
    # historical outlier rate, by a size drawn from the historical outlier sizes.
    if out.any():
        jumps = (y_raw - y)[out]
        # Jeffreys estimate (k + 0.5) / (n + 1): a few observed spikes is a noisy rate.
        hit = rng.random(L.shape) < (out.sum() + 0.5) / (len(out) + 1)
        L = L + hit * rng.choice(jumps, size=L.shape)
    # Cap the log path so a runaway simulated path cannot overflow on expm1.
    cap = y.max() + np.log(1e4)
    P = np.expm1(np.clip(L, None, cap))
    P = np.clip(P, 0, None)
    q = np.percentile(P, [2.5, 10, 50, 90, 97.5], axis=0)
    # Prepend the last 6 observed days so the first forecast weeks are full 7-day means.
    tail = np.tile(s.to_numpy()[-(SEASON - 1) :], (P.shape[0], 1))
    roll = pd.DataFrame(np.hstack([tail, P]).T).rolling(SEASON).mean().to_numpy()[SEASON - 1 :]
    wb = np.percentile(roll, [2.5, 10, 50, 90, 97.5], axis=1)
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
