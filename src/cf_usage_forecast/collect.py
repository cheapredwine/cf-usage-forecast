"""Collect daily usage series from the GraphQL Analytics API.

For every dataset: ask the Settings node what the token can read (enabled,
availableFields, notOlderThan, maxDuration, maxPageSize), request only fields
that exist, page through the full retention window in maxDuration-sized chunks,
and return one daily series per metric. A dataset that cannot be read is skipped
and its reason is recorded; it never stops the other datasets.
"""

from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import dataclass, field

import pandas as pd

from .catalog import CATALOG, Dataset, Metric
from .client import ApiError, Client

HEX32 = re.compile(r"^[0-9a-f]{32}$")
DAY = 86400


@dataclass
class DatasetStatus:
    key: str
    node: str
    ok: bool
    detail: str
    warnings: list[str] = field(default_factory=list)


@dataclass
class Collection:
    series: dict[str, pd.Series]  # metric key -> daily values (DatetimeIndex, UTC dates)
    status: list[DatasetStatus]
    zones: int


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def field_available(path: str, available: list[str] | None) -> bool:
    """True when `path` ("sum.requests", "dimensions.date", "count") is listed.

    The Settings node reports nested fields as a path; separators vary, so the
    comparison ignores them. No list at all means the API gave nothing to check
    against, so the field is assumed present and the query itself is the test.
    """
    if not available:
        return True
    names = {_norm(a) for a in available}
    return _norm(path) in names


def _settings_query(scope: str, tag: str, node: str) -> str:
    sel = "enabled availableFields maxDuration notOlderThan maxPageSize"
    if scope == "account":
        head = f'accounts(filter: {{accountTag: "{tag}"}})'
    else:
        head = f'zones(filter: {{zoneTag: "{tag}"}})'
    return f"query {{ viewer {{ {head} {{ settings {{ {node} {{ {sel} }} }} }} }} }}"


def build_query(
    ds: Dataset, scope_tag: str, metrics: list[Metric], start: dt.date, end: dt.date, limit: int
) -> str:
    """Query one chunk [start, end] (inclusive dates) for one dataset."""
    if ds.time_filter == "date":
        flt = f'date_geq: "{start.isoformat()}", date_leq: "{end.isoformat()}"'
    else:
        flt = (
            f'datetime_geq: "{start.isoformat()}T00:00:00Z", '
            f'datetime_lt: "{(end + dt.timedelta(days=1)).isoformat()}T00:00:00Z"'
        )
    dims = " ".join(("date", *ds.extra_dims))
    groups: dict[str, list[str]] = {}
    top: list[str] = []
    for m in metrics:
        if "." in m.path:
            agg, leaf = m.path.split(".", 1)
            groups.setdefault(agg, []).append(leaf)
        else:
            top.append(m.path)
    sel = " ".join(top + [f"{a} {{ {' '.join(sorted(set(f)))} }}" for a, f in groups.items()])
    scope = (
        f'accounts(filter: {{accountTag: "{scope_tag}"}})'
        if ds.scope == "account"
        else f'zones(filter: {{zoneTag: "{scope_tag}"}})'
    )
    return (
        f"query {{ viewer {{ {scope} {{ rows: {ds.node}(limit: {limit}, "
        f"filter: {{ {flt} }}) {{ dimensions {{ {dims} }} {sel} }} }} }} }}"
    )


def _scope_list(data: dict, scope: str) -> list:
    viewer = data.get("viewer")
    if not isinstance(viewer, dict):
        raise ApiError("response missing viewer")
    key = "accounts" if scope == "account" else "zones"
    items = viewer.get(key)
    if not isinstance(items, list) or len(items) != 1:
        raise ApiError(f"expected exactly one {key[:-1]} in response, got {items!r:.80}")
    return items


def _pluck(row: dict, path: str) -> float:
    cur: object = row
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            raise ApiError(f"response row missing field {path}")
        cur = cur[part]
    if cur is None:
        raise ApiError(f"response field {path} is null")
    try:
        v = float(cur)
    except TypeError, ValueError:
        raise ApiError(f"response field {path} is not a number") from None
    if not math.isfinite(v) or v < 0:
        raise ApiError(f"response field {path} is {v}, expected a finite value >= 0")
    return v


def _row_date(row: dict, start: dt.date, end: dt.date) -> dt.date:
    dims = row.get("dimensions") if isinstance(row, dict) else None
    raw = dims.get("date") if isinstance(dims, dict) else None
    try:
        day = dt.date.fromisoformat(str(raw)[:10])
    except ValueError:
        raise ApiError(f"response row has no valid dimensions.date ({raw!r:.40})") from None
    if not start <= day <= end:
        raise ApiError(f"response row dated {day} is outside the requested {start} to {end}")
    return day


@dataclass
class Window:
    start: dt.date
    end: dt.date
    chunk_days: int
    limit: int


def plan_window(settings: dict, today: dt.date, max_days: int) -> Window:
    """Turn Settings limits into an inclusive day range and a chunk size."""
    for k in ("notOlderThan", "maxDuration"):
        if not isinstance(settings.get(k), int | float) or settings[k] <= 0:
            raise ApiError(f"settings missing {k}")
    end = today - dt.timedelta(days=1)  # today is partial; never include it
    # First full UTC day inside retention: now minus notOlderThan, rounded up a day.
    reach_days = math.floor(settings["notOlderThan"] / DAY) - 1
    start = max(end - dt.timedelta(days=reach_days - 1), end - dt.timedelta(days=max_days - 1))
    chunk = math.floor(settings["maxDuration"] / DAY)
    if chunk < 1:
        raise ApiError(f"maxDuration {settings['maxDuration']}s is under one day")
    if start > end:
        raise ApiError("retention window is shorter than one full day")
    if not isinstance(settings.get("maxPageSize"), int) or settings["maxPageSize"] < 1:
        raise ApiError("settings missing maxPageSize")
    return Window(start, end, chunk, int(settings["maxPageSize"]))


def _chunks(w: Window):
    cur = w.start
    while cur <= w.end:
        stop = min(cur + dt.timedelta(days=w.chunk_days - 1), w.end)
        yield cur, stop
        cur = stop + dt.timedelta(days=1)


def _fetch_scope(
    client: Client, ds: Dataset, tag: str, today: dt.date, max_days: int, warnings: list[str]
) -> tuple[Window, list[Metric], dict[str, pd.Series], list[str]]:
    data, warn = client.graphql(_settings_query(ds.scope, tag, ds.node), {})
    warnings.extend(warn)
    s = _scope_list(data, ds.scope)[0].get("settings", {}).get(ds.node)
    if not isinstance(s, dict):
        raise ApiError("settings node missing")
    if not s.get("enabled"):
        raise ApiError("not enabled for this token or plan")
    avail = s.get("availableFields")
    for d in ("date", *ds.extra_dims):
        if not field_available(f"dimensions.{d}", avail):
            raise ApiError(f"dimension {d} not available")
    if not avail:
        warnings.append(
            f"{ds.node}: Settings listed no availableFields; fields were not pre-checked"
        )
    metrics = [m for m in ds.metrics if field_available(m.path, avail)]
    dropped = [m.path for m in ds.metrics if m not in metrics]
    if not metrics:
        raise ApiError(f"none of the fields are available ({', '.join(dropped)})")
    cap = s.get("maxNumberOfFields")
    if isinstance(cap, int) and len(metrics) + 1 + len(ds.extra_dims) > cap:
        raise ApiError(f"query needs more fields than maxNumberOfFields ({cap})")
    w = plan_window(s, today, max_days)
    acc: dict[str, dict[dt.date, float]] = {m.key: {} for m in metrics}
    for a, b in _chunks(w):
        data, warn = client.graphql(build_query(ds, tag, metrics, a, b, w.limit), {})
        warnings.extend(warn)
        rows = _scope_list(data, ds.scope)[0].get("rows")
        if not isinstance(rows, list):
            raise ApiError("response missing rows")
        if len(rows) >= w.limit:
            raise ApiError(f"{len(rows)} rows hit the page limit {w.limit}; result would be cut")
        for r in rows:
            day = _row_date(r, a, b)
            for m in metrics:
                # Extra dims (bucketName) are summed: total storage = sum over buckets.
                acc[m.key][day] = acc[m.key].get(day, 0.0) + _pluck(r, m.path)
    idx = pd.date_range(w.start, w.end, freq="D")
    out: dict[str, pd.Series] = {}
    for m in metrics:
        ser = pd.Series({pd.Timestamp(k): v for k, v in acc[m.key].items()}, dtype=float)
        ser = ser.reindex(idx)
        # A day with no row means no activity for a flow; for a level it is unknown.
        out[m.key] = ser.fillna(0.0) if m.kind == "flow" else ser.interpolate(limit_area="inside")
    return w, metrics, out, dropped


def collect(
    client: Client,
    account_id: str,
    zone_ids: list[str],
    *,
    today: dt.date,
    max_days: int = 730,
    only: set[str] | None = None,
) -> Collection:
    if not HEX32.match(account_id):
        raise ApiError("account id must be 32 lowercase hex characters")
    series: dict[str, pd.Series] = {}
    status: list[DatasetStatus] = []
    for ds in CATALOG:
        if only and ds.key not in only:
            continue
        warnings: list[str] = []
        try:
            if ds.scope == "account":
                w, metrics, out, dropped = _fetch_scope(
                    client, ds, account_id, today, max_days, warnings
                )
                series.update(out)
                detail = f"{w.start} to {w.end}"
            else:
                if not zone_ids:
                    raise ApiError("no zones in the account")
                per_zone = []
                for z in zone_ids:
                    if not HEX32.match(z):
                        raise ApiError("zone id is not 32 hex characters")
                    per_zone.append(_fetch_scope(client, ds, z, today, max_days, warnings))
                # Zones can have different retention. Summing over a longer range for
                # some zones would fake growth, so keep only the range every zone covers.
                start = max(p[0].start for p in per_zone)
                end = min(p[0].end for p in per_zone)
                keys = set.intersection(*({m.key for m in p[1]} for p in per_zone))
                if not keys or start > end:
                    raise ApiError("zones share no common metrics or date range")
                dropped = sorted({d for p in per_zone for d in p[3]})
                for k in keys:
                    total = sum(p[2][k].loc[str(start) : str(end)] for p in per_zone)
                    series[k] = total
                detail = f"{start} to {end}, {len(zone_ids)} zones"
            if dropped:
                detail += f"; fields not available: {', '.join(dropped)}"
            status.append(DatasetStatus(ds.key, ds.node, True, detail, sorted(set(warnings))))
        except ApiError as e:
            status.append(DatasetStatus(ds.key, ds.node, False, str(e), sorted(set(warnings))))
    return Collection(series, status, len(zone_ids))


def to_frame(col: Collection) -> pd.DataFrame:
    """Long format: metric, date, value (one CSV for offline re-analysis)."""
    parts = [
        pd.DataFrame({"metric": k, "date": s.index.date, "value": s.to_numpy()})
        for k, s in col.series.items()
    ]
    if not parts:
        return pd.DataFrame(columns=["metric", "date", "value"])
    return pd.concat(parts, ignore_index=True)


def from_frame(df: pd.DataFrame) -> dict[str, pd.Series]:
    for c in ("metric", "date", "value"):
        if c not in df.columns:
            raise ValueError(f"CSV missing column {c}")
    out = {}
    for k, g in df.groupby("metric"):
        s = pd.Series(g["value"].astype(float).to_numpy(), index=pd.DatetimeIndex(g["date"]))
        out[str(k)] = s.sort_index().asfreq("D")
    return out
