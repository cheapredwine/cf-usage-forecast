import datetime as dt
import json
import re

import httpx
import pytest

from cf_usage_forecast import collect
from cf_usage_forecast.catalog import CATALOG
from cf_usage_forecast.client import ApiError, Client

ACCT = "0123456789abcdef0123456789abcdef"
ZONE_A = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
ZONE_B = "bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb"
TODAY = dt.date(2026, 12, 29)
DS = {d.key: d for d in CATALOG}


def settings(not_older_days=31, max_days=8, enabled=True, fields=None, page=10000):
    return {
        "enabled": enabled,
        "availableFields": fields,
        "maxDuration": max_days * 86400,
        "notOlderThan": not_older_days * 86400,
        "maxPageSize": page,
    }


class FakeApi:
    """Answers settings and data queries; rows are one per day with value 1 (or per zone)."""

    def __init__(self, settings_by_tag, value_by_tag=None, row_fn=None):
        self.settings_by_tag = settings_by_tag
        self.value_by_tag = value_by_tag or {}
        self.row_fn = row_fn
        self.queries = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        q = json.loads(request.content)["query"]
        self.queries.append(q)
        tag = re.search(r'(?:accountTag|zoneTag): "([0-9a-f]+)"', q).group(1)
        scope = "accounts" if "accountTag" in q else "zones"
        node = re.search(r"settings \{ (\w+) \{", q)
        if node:
            body = {
                "data": {
                    "viewer": {scope: [{"settings": {node.group(1): self.settings_by_tag[tag]}}]}
                }
            }
            return httpx.Response(200, json=body)
        if "date_geq" in q:
            a = dt.date.fromisoformat(re.search(r'date_geq: "([\d-]+)"', q).group(1))
            b = dt.date.fromisoformat(re.search(r'date_leq: "([\d-]+)"', q).group(1))
        else:
            a = dt.date.fromisoformat(re.search(r'datetime_geq: "([\d-]+)T', q).group(1))
            b = dt.date.fromisoformat(re.search(r'datetime_lt: "([\d-]+)T', q).group(1))
            b -= dt.timedelta(days=1)
        rows = []
        d = a
        while d <= b:
            v = self.value_by_tag.get(tag, 1)
            row = {
                "dimensions": {"date": d.isoformat()},
                "count": v,
                "sum": {
                    "requests": v,
                    "subrequests": v,
                    "cpuTimeUs": v,
                    "bytes": v,
                    "cachedBytes": v,
                },
            }
            rows.append(self.row_fn(row) if self.row_fn else row)
            d += dt.timedelta(days=1)
        return httpx.Response(200, json={"data": {"viewer": {scope: [{"rows": rows}]}}})


def client_for(api):
    return Client("test-token", transport=httpx.MockTransport(api), sleep=lambda s: None)


def test_field_available_ignores_separators():
    assert collect.field_available("sum.requests", ["sum_requests", "count"])
    assert collect.field_available("dimensions.date", ["dimensions.date"])
    assert not collect.field_available("sum.cpuTimeUs", ["sum_requests"])
    assert collect.field_available("anything", None)


def test_plan_window_excludes_today_and_respects_retention():
    w = collect.plan_window(settings(31, 8), TODAY, 730)
    assert w.end == TODAY - dt.timedelta(days=1)
    assert (w.end - w.start).days + 1 == 30
    assert w.chunk_days == 8
    w = collect.plan_window(settings(400, 31), TODAY, 90)
    assert (w.end - w.start).days + 1 == 90


def test_plan_window_rejects_missing_settings():
    with pytest.raises(ApiError):
        collect.plan_window({"maxDuration": 86400}, TODAY, 30)


def test_account_dataset_collects_full_window_in_chunks():
    api = FakeApi({ACCT: settings(31, 8)})
    c = collect.collect(client_for(api), ACCT, [], today=TODAY, only={"workers"})
    s = c.series["workers_requests"]
    assert len(s) == 30 and (s == 1).all()
    assert s.index[-1].date() == TODAY - dt.timedelta(days=1)
    data_queries = [q for q in api.queries if "settings" not in q]
    assert len(data_queries) == 4  # 30 days in 8-day chunks
    assert c.status[0].ok


def test_unavailable_fields_are_dropped_and_reported():
    fields = ["dimensions.date", "sum.requests"]
    api = FakeApi({ACCT: settings(31, 31, fields=fields)})
    c = collect.collect(client_for(api), ACCT, [], today=TODAY, only={"workers"})
    assert set(c.series) == {"workers_requests"}
    assert "sum.cpuTimeUs" in c.status[0].detail
    assert "cpuTimeUs" not in [q for q in api.queries if "settings" not in q][0]


def test_disabled_dataset_is_skipped_not_fatal():
    api = FakeApi({ACCT: settings(enabled=False)})
    c = collect.collect(client_for(api), ACCT, [], today=TODAY, only={"workers", "kv"})
    assert c.series == {}
    assert [s.ok for s in c.status] == [False, False]
    assert "not enabled" in c.status[0].detail


def test_page_limit_hit_is_an_error_not_a_silent_cut():
    api = FakeApi({ACCT: settings(31, 31, page=10)})
    c = collect.collect(client_for(api), ACCT, [], today=TODAY, only={"workers"})
    assert not c.status[0].ok and "page limit" in c.status[0].detail


def test_missing_field_in_row_is_an_error():
    def drop(row):
        del row["sum"]["requests"]
        return row

    api = FakeApi({ACCT: settings(31, 31)}, row_fn=drop)
    c = collect.collect(client_for(api), ACCT, [], today=TODAY, only={"workers"})
    assert not c.status[0].ok and "missing field sum.requests" in c.status[0].detail


def test_zones_summed_over_common_window_only():
    # Zone A keeps 31 days, zone B 365; summing B's extra days would fake growth.
    api = FakeApi(
        {ZONE_A: settings(31, 31), ZONE_B: settings(365, 31)}, value_by_tag={ZONE_A: 2, ZONE_B: 3}
    )
    c = collect.collect(client_for(api), ACCT, [ZONE_A, ZONE_B], today=TODAY, only={"http"})
    s = c.series["http_requests"]
    assert len(s) == 30 and (s == 5).all()
    assert "2 zones" in c.status[0].detail


def test_build_query_uses_datetime_bounds_half_open():
    q = collect.build_query(
        DS["workers"],
        ACCT,
        list(DS["workers"].metrics),
        dt.date(2026, 12, 1),
        dt.date(2026, 12, 7),
        100,
    )
    assert 'datetime_geq: "2026-12-01T00:00:00Z"' in q
    assert 'datetime_lt: "2026-12-08T00:00:00Z"' in q
    assert "sum { cpuTimeUs requests subrequests }" in q


def test_rejects_malformed_account_id():
    with pytest.raises(ApiError):
        collect.collect(client_for(FakeApi({})), "not-an-id", [], today=TODAY)


def test_csv_round_trip():
    api = FakeApi({ACCT: settings(31, 31)})
    c = collect.collect(client_for(api), ACCT, [], today=TODAY, only={"workers"})
    back = collect.from_frame(collect.to_frame(c))
    assert back["workers_requests"].equals(c.series["workers_requests"].asfreq("D"))


def test_rows_exactly_at_page_limit_are_an_error():
    # 10-day chunks with a 10-row cap: a full page may be a cut page.
    api = FakeApi({ACCT: settings(31, 10, page=10)})
    c = collect.collect(client_for(api), ACCT, [], today=TODAY, only={"workers"})
    assert not c.status[0].ok and "page limit" in c.status[0].detail


@pytest.mark.parametrize("bad", ["NaN", -1, "x", None])
def test_non_finite_or_negative_values_are_errors(bad):
    def poison(row):
        row["sum"]["requests"] = bad
        return row

    api = FakeApi({ACCT: settings(31, 31)}, row_fn=poison)
    c = collect.collect(client_for(api), ACCT, [], today=TODAY, only={"workers"})
    assert not c.status[0].ok and "sum.requests" in c.status[0].detail


@pytest.mark.parametrize("date", ["2020-01-01", None, "garbage"])
def test_bad_or_out_of_range_dates_are_errors(date):
    def redate(row):
        row["dimensions"]["date"] = date
        return row

    api = FakeApi({ACCT: settings(31, 31)}, row_fn=redate)
    c = collect.collect(client_for(api), ACCT, [], today=TODAY, only={"workers"})
    assert not c.status[0].ok and "date" in c.status[0].detail


def test_settings_without_page_size_is_an_error():
    s = settings(31, 31)
    del s["maxPageSize"]
    api = FakeApi({ACCT: s})
    c = collect.collect(client_for(api), ACCT, [], today=TODAY, only={"workers"})
    assert not c.status[0].ok and "maxPageSize" in c.status[0].detail


def test_field_cap_from_settings_is_enforced():
    s = settings(31, 31)
    s["maxNumberOfFields"] = 2  # workers needs date + 3 metrics
    api = FakeApi({ACCT: s})
    c = collect.collect(client_for(api), ACCT, [], today=TODAY, only={"workers"})
    assert not c.status[0].ok and "maxNumberOfFields" in c.status[0].detail
    assert "maxNumberOfFields" in api.queries[0]


@pytest.mark.parametrize("bad", [True, "2026-12-01junk"])
def test_booleans_and_junk_dates_are_errors(bad):
    def poison(row):
        if isinstance(bad, bool):
            row["sum"]["requests"] = bad
        else:
            row["dimensions"]["date"] = bad
        return row

    api = FakeApi({ACCT: settings(31, 31)}, row_fn=poison)
    c = collect.collect(client_for(api), ACCT, [], today=TODAY, only={"workers"})
    assert not c.status[0].ok


def test_zone_data_outside_common_window_is_never_requested():
    # Zone B keeps a year, but only the 30 days every zone covers are fetched, so a
    # failure in B's older data cannot sink the dataset.
    api = FakeApi({ZONE_A: settings(31, 31), ZONE_B: settings(365, 31)})
    c = collect.collect(client_for(api), ACCT, [ZONE_A, ZONE_B], today=TODAY, only={"http"})
    assert c.status[0].ok
    starts = [re.search(r'date_geq: "([\d-]+)"', q) for q in api.queries]
    starts = [dt.date.fromisoformat(m.group(1)) for m in starts if m]
    assert len(starts) == 2  # one data query per zone
    assert min(starts) >= TODAY - dt.timedelta(days=30)


def test_field_cap_is_checked_after_zone_intersection():
    # Zone A lists all three HTTP metrics, zone B only requests. The final query is
    # date + requests = 2 fields, which fits a cap of 2.
    a = settings(31, 31)
    a["maxNumberOfFields"] = 2
    b = settings(31, 31, fields=["dimensions.date", "sum.requests"])
    api = FakeApi({ZONE_A: a, ZONE_B: b})
    c = collect.collect(client_for(api), ACCT, [ZONE_A, ZONE_B], today=TODAY, only={"http"})
    assert c.status[0].ok, c.status[0].detail
    assert set(c.series) == {"http_requests"}
