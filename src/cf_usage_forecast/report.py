"""Charts (PNG) and an HTML + Markdown report."""

from __future__ import annotations

import base64
import html
import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .catalog import Metric  # noqa: E402
from .collect import DatasetStatus  # noqa: E402
from .stats import Forecast, Trend  # noqa: E402

ORANGE = "#F6821F"
BLUE = "#1F6FB2"


def human(v: float | None, unit: str) -> str:
    if v is None or not np.isfinite(v):
        return "n/a"
    if unit == "bytes":
        for u in ("B", "KB", "MB", "GB", "TB", "PB"):
            if abs(v) < 1000:
                return f"{v:,.1f} {u}"
            v /= 1000
        return f"{v:,.1f} EB"
    for u, d in (("T", 1e12), ("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(v) >= d:
            return f"{v / d:,.2f}{u}"
    return f"{v:,.0f}"


def pct(v: float | None) -> str:
    if v is None or not np.isfinite(v):
        return "n/a"
    if abs(v) > 9.99:
        return ">+999%" if v > 0 else "<-999%"
    return f"{v:+.0%}"


@dataclass
class Entry:
    metric: Metric
    history: pd.Series
    fc: Forecast
    trend: Trend


def chart(e: Entry, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 4.6), dpi=120)
    h = e.history
    ax.plot(h.index, h.values, ".", color="#999", ms=3, label="daily")
    ax.plot(h.index, h.rolling(7, min_periods=1).mean(), color=BLUE, lw=1.6, label="7-day mean")
    if e.fc.outliers.any():
        o = h[e.fc.outliers.reindex(h.index, fill_value=False)]
        ax.plot(o.index, o.values, "x", color="crimson", ms=6, label="outlier (modeled as jumps)")
    if len(e.fc.dates) and e.fc.weekly_bands is not None:
        d, wb = e.fc.dates, e.fc.weekly_bands
        ax.fill_between(d, wb[0], wb[4], color=ORANGE, alpha=0.15, lw=0, label="95% interval")
        ax.fill_between(d, wb[1], wb[3], color=ORANGE, alpha=0.32, lw=0, label="80% interval")
        ax.plot(d, wb[2], color=ORANGE, lw=1.8, label="forecast median")
        ax.axvline(h.index[-1], color="#444", ls="--", lw=0.8)
    ax.set_title(f"{e.metric.label} (forecast bands are 7-day means)", loc="left", fontsize=12)
    ax.yaxis.set_major_formatter(
        matplotlib.ticker.FuncFormatter(lambda v, _: human(v, e.metric.unit))
    )
    loc = mdates.AutoDateLocator(minticks=6, maxticks=14)
    ax.xaxis.set_major_locator(loc)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(loc))
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=8, ncol=6, frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def overview(entries: list[Entry], path: Path) -> None:
    """Trailing 28-day mean of each metric (outliers removed), indexed to 100 at the start."""
    rows = [e for e in entries if len(e.history) >= 28]
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(11, 4.2), dpi=120)
    for e in rows:
        # Outlier-cleaned values, so one spike does not lift the line for four weeks.
        r = e.fc.fitted_history.rolling(28, min_periods=28).mean().dropna()
        if len(r) and r.iloc[0] > 0:
            ax.plot(r.index, 100 * r / r.iloc[0], lw=1.4, label=e.metric.label)
    ax.axhline(100, color="#444", lw=0.6)
    ax.set_title("Usage index (28-day mean, outliers removed, first full window = 100)", loc="left")
    ax.set_yscale("log")
    ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter("%.0f"))
    ax.yaxis.set_minor_formatter(matplotlib.ticker.FormatStrFormatter("%.0f"))
    ax.grid(alpha=0.25, which="both")
    ax.legend(fontsize=7, ncol=2, frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _img(path: Path) -> str:
    return "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()


def summary_rows(entries: list[Entry], horizon: int) -> list[dict[str, str]]:
    rows = []
    for e in entries:
        m, fc, t = e.metric, e.fc, e.trend
        recent = e.history.iloc[-28:].mean() if len(e.history) else float("nan")
        if m.kind == "flow" and fc.total_next:
            nxt = (
                f"{human(fc.total_next['p50'], m.unit)} "
                f"({human(fc.total_next['p10'], m.unit)} to "
                f"{human(fc.total_next['p90'], m.unit)})"
            )
            # Run-rate from the outlier-cleaned last 28 days, scaled to the horizon.
            run = fc.fitted_history.iloc[-28:].mean() * len(fc.dates)
            vs = pct(fc.total_next["p50"] / run - 1) if run > 0 else "n/a"
        elif len(fc.dates):
            nxt = (
                f"{human(fc.median[-1], m.unit)} on {fc.dates[-1].date()} "
                f"({human(fc.lo80[-1], m.unit)} to {human(fc.hi80[-1], m.unit)})"
            )
            vs = pct(fc.median[-1] / e.history.iloc[-1] - 1) if e.history.iloc[-1] > 0 else "n/a"
        else:
            nxt, vs = "not forecast", "n/a"
        growth = (
            "n/a"
            if t.annual_growth is None
            else f"{pct(t.annual_growth)} [{pct(t.growth_lo)}, {pct(t.growth_hi)}]"
        )
        sig = "n/a" if t.p_value is None else f"{t.p_value:.3f}"
        rows.append(
            {
                "Metric": m.label,
                "History": f"{fc.history_days} d",
                "Last 28 d avg/day": human(recent, m.unit),
                "Trend/yr (95% CI)": growth,
                "Mann-Kendall p": sig,
                f"Next {horizon} d, median (80%)": nxt,
                "Change vs now": vs,
                "Confidence": fc.tier,
                "Models": ", ".join(fc.models_used) or "none",
            }
        )
    return rows


METHOD = """\
Each metric is a daily series from the GraphQL Analytics API, pulled over the full
retention window the token can read (from the Settings node), excluding today.

- **Scale.** Models run on log(1 + value), so growth is multiplicative and noise scales
  with level. Results are transformed back; quantiles survive the transform exactly.
- **Outliers.** A weekday-aware Hampel filter (7-day centered median plus a per-weekday
  effect; 3.5 robust standard deviations) flags spikes. They are replaced by the expected
  value for fitting only, and marked with x on the charts.
- **Models.** Seasonal naive (weekly random walk, the benchmark); recent level (weekday
  bootstrap, no trend in the median, plus a zero-centered drift sized by the Theil-Sen
  slope uncertainty so its bands admit trends the data cannot rule out); ETS with
  additive errors, damped additive trend and weekly seasonality; robust trend (Theil-Sen
  slope, weekday profile, one-week block bootstrap of residuals, slope drawn from its
  95% interval).
- **Selection.** Rolling-origin cross-validation (up to 4 folds, horizon 7 to 28 days)
  scores each model by MASE. Models that beat the benchmark and score within 5% of the
  best one form an equal-weight combination (their simulated paths are pooled). If no
  model beats the benchmark, the benchmark is used. Cross-validation only looks up to 28
  days ahead, so when the horizon is longer than the history the robust (undamped) trend
  is always added to the pool as a hedge between "growth fades" and "growth lasts".
- **Spikes.** Outlier days are removed for fitting but put back into the simulation as
  jumps: each future day jumps with the historical outlier rate, by a historical size.
- **Change vs now.** For flows (requests, bytes), the median forecast total against the
  current run-rate: the outlier-cleaned mean of the last 28 days times the horizon. For
  levels (stored bytes), the median at the horizon against the latest value.
- **Intervals and totals.** 2,000 simulated paths per metric. Bands are path quantiles;
  the 12-month total is the quantile of path sums, which keeps day-to-day correlation
  (adding daily quantiles would assume every day lands on the same quantile).
- **Trend test.** Weekly totals (full weeks only) remove the weekday cycle. Mann-Kendall
  (Kendall tau against time) tests for a monotonic trend; Theil-Sen gives the annualized
  growth rate and its 95% interval. Weekly sums still carry some autocorrelation, so
  treat p-values near 0.05 as borderline.
- **Confidence.** none (< 28 days), low (< 90), moderate (< 365), good (>= 365 days).
  Cross-validation only tests short horizons; a 12-month forecast from a few months of
  data is an extrapolation of the recent trend, damped, not a prediction of events
  (launches, migrations, attacks) that the data has not seen. Yearly seasonality needs
  at least two years of history and is not modeled.
"""


SAFE_KEY = re.compile(r"^[a-z0-9_]{1,64}$")
ARTIFACTS = ("report.html", "report.md", "forecast.csv")


def write(
    out: Path,
    entries: list[Entry],
    status: list[DatasetStatus],
    *,
    title: str,
    subtitle: str,
    warnings: list[str],
    horizon: int,
) -> tuple[Path, Path]:
    for e in entries:  # metric keys become file names: never let one leave charts/
        if not SAFE_KEY.match(e.metric.key):
            raise ValueError(f"unsafe metric key {e.metric.key!r}")
    out.mkdir(parents=True, exist_ok=True)
    charts = out / "charts"
    # A rerun must not embed or leave behind the previous run's charts or forecast.
    if charts.is_dir():
        for f in charts.glob("*.png"):
            f.unlink()
    for name in ARTIFACTS:
        (out / name).unlink(missing_ok=True)
    charts.mkdir(exist_ok=True)
    for e in entries:
        chart(e, charts / f"{e.metric.key}.png")
    overview(entries, charts / "overview.png")

    rows = summary_rows(entries, horizon)
    cols = list(rows[0].keys()) if rows else []

    # Forecast CSV (daily median and bands) for every forecast metric.
    frames = [
        pd.DataFrame(
            {
                "metric": e.metric.key,
                "date": e.fc.dates.date,
                "p2.5": e.fc.lo95,
                "p10": e.fc.lo80,
                "p50": e.fc.median,
                "p90": e.fc.hi80,
                "p97.5": e.fc.hi95,
            }
        )
        for e in entries
        if len(e.fc.dates)
    ]
    if frames:
        pd.concat(frames).to_csv(out / "forecast.csv", index=False)

    # Markdown
    md = [f"# {title}", "", subtitle, "", "## Summary", ""]
    if rows:
        md += ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        md += ["| " + " | ".join(r[c] for c in cols) + " |" for r in rows]
    md += ["", "## Datasets", ""]
    md += [f"- `{s.node}`: {'ok' if s.ok else 'skipped'}: {s.detail}" for s in status]
    if warnings:
        md += ["", "## API warnings", ""] + [f"- {w}" for w in warnings]
    md += ["", "## Notes per metric", ""]
    for e in entries:
        cv = ", ".join(f"{k} {v:.2f}" for k, v in e.fc.cv_mase.items())
        md += [f"### {e.metric.label}", "", f"![{e.metric.label}](charts/{e.metric.key}.png)", ""]
        md += [f"- Cross-validation MASE (lower is better): {cv or 'n/a'}"]
        md += [f"- {n}" for n in e.fc.notes]
        md += [""]
    md += ["## Statistical method", "", METHOD]
    md_path = out / "report.md"
    md_path.write_text("\n".join(md))

    # HTML (self-contained: charts embedded)
    esc = html.escape
    parts = [
        "<!doctype html><html lang=en><meta charset=utf-8>",
        f"<title>{esc(title)}</title>",
        "<style>body{font:14px/1.5 system-ui,sans-serif;max-width:1180px;margin:2rem auto;"
        "padding:0 1rem;color:#222}table{border-collapse:collapse;width:100%;font-size:12.5px}"
        "td,th{border-bottom:1px solid #ddd;padding:.35rem .5rem;text-align:left;"
        "vertical-align:top}th{background:#f6f6f6}img{max-width:100%}"
        ".bad{color:#a40}.muted{color:#666}h1{margin-bottom:0}</style>",
        f"<h1>{esc(title)}</h1><p class=muted>{esc(subtitle)}</p>",
    ]
    if (charts / "overview.png").exists():
        parts.append(f"<img alt='Usage index' src='{_img(charts / 'overview.png')}'>")
    parts.append(
        "<h2>Summary</h2><table><tr>" + "".join(f"<th>{esc(c)}</th>" for c in cols) + "</tr>"
    )
    for r in rows:
        parts.append("<tr>" + "".join(f"<td>{esc(r[c])}</td>" for c in cols) + "</tr>")
    parts.append("</table><h2>Datasets</h2><ul>")
    for s in status:
        cls = "" if s.ok else " class=bad"
        parts.append(
            f"<li{cls}><code>{esc(s.node)}</code>: "
            f"{'ok' if s.ok else 'skipped'}: {esc(s.detail)}</li>"
        )
    parts.append("</ul>")
    if warnings:
        parts.append(
            "<h2>API warnings</h2><ul>" + "".join(f"<li>{esc(w)}</li>" for w in warnings) + "</ul>"
        )
    for e in entries:
        cv = ", ".join(f"{k} {v:.2f}" for k, v in e.fc.cv_mase.items())
        parts.append(
            f"<h2>{esc(e.metric.label)}</h2>"
            f"<img alt='{esc(e.metric.label)}' "
            f"src='{_img(charts / (e.metric.key + '.png'))}'><ul>"
            f"<li>Cross-validation MASE (lower is better): {esc(cv or 'n/a')}</li>"
            + "".join(f"<li>{esc(n)}</li>" for n in e.fc.notes)
            + "</ul>"
        )
    method_html = esc(METHOD).replace("**", "")
    parts.append(
        f"<h2>Statistical method</h2><pre style='white-space:pre-wrap'>{method_html}</pre></html>"
    )
    html_path = out / "report.html"
    html_path.write_text("\n".join(parts))
    return html_path, md_path
