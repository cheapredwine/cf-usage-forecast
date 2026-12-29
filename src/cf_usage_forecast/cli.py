"""cf-usage-forecast: pull usage via GraphQL, test trends, forecast 12 months, chart it."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from . import collect as col
from . import report, stats, synth
from .catalog import CATALOG, all_metrics
from .client import ApiError, Client, load_account_id, load_token

ROOT = Path(__file__).resolve().parents[2]


def _today() -> dt.date:
    """Today's date in UTC (the API's day boundaries are UTC)."""
    return dt.datetime.now(dt.UTC).date()


def fresh_dir(requested: str | None, default: Path) -> Path:
    """Each run gets its own folder, so a failed or partial run can never mix with, or
    delete, an earlier run's files. An explicit --out must be new or empty."""
    out = Path(requested) if requested else default
    if out.exists() and (not out.is_dir() or any(out.iterdir())):
        raise ApiError(f"{out} already exists and is not empty; choose a new --out")
    out.mkdir(parents=True, exist_ok=True)
    claim(out)
    return out


def claim(out: Path) -> None:
    """Atomic claim: of two runs that both saw the folder empty, only one gets it."""
    try:
        os.close(os.open(out / ".claimed", os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        raise ApiError(f"{out} is already in use by another run") from None


def _stamp() -> str:
    """A UTC timestamp for naming a new output folder."""
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H%M%SZ")


def analyze(
    series: dict[str, pd.Series],
    out: Path,
    *,
    title: str,
    subtitle: str,
    status: list[col.DatasetStatus],
    horizon: int,
    seed: int,
) -> tuple[Path, Path]:
    """Forecast and trend-test every series, then write the report.

    Unknown metric names (from a hand-edited CSV) are skipped, so they can never
    become file names.
    """
    metrics = all_metrics()
    entries = []
    for key, s in series.items():
        m = metrics.get(key)
        if m is None:  # only catalog metrics: CSV names never become file paths
            print(f"skipping unknown metric {key[:40]!r}", file=sys.stderr)
            continue
        # Trim unknown edges only; interior gaps stay as rows so weekdays keep their place.
        s = s.loc[s.first_valid_index() : s.last_valid_index()] if s.notna().any() else s
        if s.empty or s.isna().all() or (s.fillna(0) == 0).all():
            continue  # nothing used: nothing to forecast or chart
        fc = stats.forecast(key, s, kind=m.kind, horizon=horizon, seed=seed)
        # Trend over the modeled regime only: across a level shift the jump reads as growth.
        regime = s.loc[fc.fit_start :] if fc.fit_start is not None else s
        entries.append(report.Entry(m, s, fc, stats.trend_test(regime)))
    warnings = sorted({w for st in status for w in st.warnings})
    return report.write(
        out, entries, status, title=title, subtitle=subtitle, warnings=warnings, horizon=horizon
    )


def resolve_account(client: Client, name: str | None) -> tuple[str, str]:
    """Return (account ID, display name) for the account to read.

    Uses the ID from CLOUDFLARE_ACCOUNT_ID or secrets/cloudflare-account-id when set;
    otherwise looks the account up by exact name (--account-name) in the accounts the
    token can list. There is no built-in default account.
    """
    env = load_account_id()
    if env:
        # Some tokens cannot list accounts; the GraphQL calls still prove access.
        try:
            names = {a.get("id"): a.get("name") for a in client.accounts()}
        except ApiError:
            return env, name or "account"
        return env, names.get(env) or name or "account"
    if not name:
        raise ApiError(
            "No account selected: put the account ID in secrets/cloudflare-account-id "
            "(mode 0600), set CLOUDFLARE_ACCOUNT_ID, or pass --account-name"
        )
    try:
        accts = client.accounts()
    except ApiError as e:
        raise ApiError(
            f"{e}. Account API tokens may not be able to list accounts: put the account ID "
            "in secrets/cloudflare-account-id (mode 0600) or set CLOUDFLARE_ACCOUNT_ID"
        ) from None
    match = [a for a in accts if a.get("name") == name]
    if len(match) != 1:
        names = ", ".join(sorted(a.get("name", "?") for a in accts)) or "none"
        raise ApiError(f"expected one account named {name!r}; token sees: {names}")
    return match[0]["id"], name


def cmd_run(a: argparse.Namespace) -> int:
    """`run`: pull usage from the API, save it, then analyze it."""
    out = fresh_dir(a.out, ROOT / "output" / _stamp())  # before any API call
    client = Client(load_token())
    try:
        acct_id, acct_name = resolve_account(client, a.account_name)
        zones = []
        if not a.only or "http" in a.only or "dns" in a.only:
            zones = [z["id"] for z in client.zones(acct_id)]
        today = _today()
        print(f"Account: {acct_name}; zones: {len(zones)}; collecting...", file=sys.stderr)
        c = col.collect(
            client,
            acct_id,
            zones,
            today=today,
            max_days=a.max_days,
            only=set(a.only) if a.only else None,
        )
    finally:
        client.close()
    col.to_frame(c).to_csv(out / "usage.csv", index=False)
    (out / "status.json").write_text(json.dumps([asdict(s) for s in c.status], indent=2))
    for s in c.status:
        print(f"  {s.node}: {'ok' if s.ok else 'skipped'}: {s.detail}", file=sys.stderr)
    if not c.series:
        print("error: no dataset could be collected; see status.json", file=sys.stderr)
        return 1
    html, md = analyze(
        c.series,
        out,
        title=f"Cloudflare usage forecast: {acct_name}",
        subtitle=f"Data through {today - dt.timedelta(days=1)} (UTC); "
        f"forecast horizon {a.horizon} days; {c.zones} zones.",
        status=c.status,
        horizon=a.horizon,
        seed=a.seed,
    )
    print(html)
    return 0


def cmd_analyze(a: argparse.Namespace) -> int:
    """`analyze`: re-run the statistics on a saved usage.csv (no API calls)."""
    csv = Path(a.csv)
    series = col.from_frame(pd.read_csv(csv))
    status_file = csv.parent / "status.json"
    status = (
        [col.DatasetStatus(**s) for s in json.loads(status_file.read_text())]
        if status_file.exists()
        else []
    )
    out = fresh_dir(a.out, csv.parent / f"analysis-{_stamp()}")
    html, _ = analyze(
        series,
        out,
        title="Cloudflare usage forecast (offline re-analysis)",
        subtitle=f"Source: {csv.name}; horizon {a.horizon} days.",
        status=status,
        horizon=a.horizon,
        seed=a.seed,
    )
    print(html)
    return 0


def cmd_demo(a: argparse.Namespace) -> int:
    """`demo`: run everything on synthetic data with known growth (no API calls)."""
    out = fresh_dir(a.out, ROOT / "output" / f"demo-{_stamp()}")
    html, _ = analyze(
        synth.demo_set(),
        out,
        title="Cloudflare usage forecast (SYNTHETIC DEMO)",
        subtitle="Synthetic data with known growth: http_requests +40%/yr, "
        "http_bytes +25%/yr, workers_requests +100%/yr (31 days), "
        "r2_operations -20%/yr (90 days). No API calls.",
        status=[],
        horizon=a.horizon,
        seed=a.seed,
    )
    print(html)
    return 0


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point. Returns the process exit code."""
    p = argparse.ArgumentParser(prog="cf-usage-forecast", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--out", help="new or empty output folder (default: a new timestamped folder under output/)"
    )
    common.add_argument("--horizon", type=int, default=365, help="days to forecast (default 365)")
    common.add_argument("--seed", type=int, default=7, help="random seed for simulation")

    r = sub.add_parser("run", parents=[common], help="pull from the API, then analyze")
    r.add_argument(
        "--account-name",
        help="exact account name to read, when no account ID is configured "
        "(secrets/cloudflare-account-id or CLOUDFLARE_ACCOUNT_ID take precedence)",
    )
    r.add_argument("--max-days", type=int, default=730, help="cap on history per dataset")
    r.add_argument(
        "--only", nargs="+", choices=[d.key for d in CATALOG], help="limit to these datasets"
    )
    r.set_defaults(fn=cmd_run)

    an = sub.add_parser("analyze", parents=[common], help="re-analyze a saved usage.csv")
    an.add_argument("csv")
    an.set_defaults(fn=cmd_analyze)

    d = sub.add_parser("demo", parents=[common], help="run on synthetic data (no API calls)")
    d.set_defaults(fn=cmd_demo)

    a = p.parse_args(argv)
    if a.horizon < 1 or a.horizon > 1095:
        p.error("--horizon must be 1 to 1095")
    try:
        return a.fn(a)
    except ApiError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
