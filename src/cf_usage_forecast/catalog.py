"""Usage datasets pulled from the GraphQL Analytics API.

Each entry names a GraphQL node, its scope (account or zone), how to filter it by
time, and the metrics to read. Node and field names follow the public docs; the
collector checks every field against the Settings node (`availableFields`) before
querying, and a dataset that fails is skipped with its exact error in the report.

kind:
  flow  - a per-day quantity (requests, bytes). Daily values add up over a year.
  level - a point-in-time quantity (stored bytes). The forecast is a level, not a sum.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class Metric:
    """One number to track per day, such as requests or stored bytes."""

    key: str  # stable id used in output files
    label: str
    path: str  # "sum.requests", "max.payloadSize", or "count"
    unit: str  # "count" or "bytes"
    kind: str = "flow"


@dataclass(frozen=True)
class Dataset:
    """One GraphQL Analytics node and how to query it for daily totals."""

    key: str
    node: str
    scope: str  # "account" or "zone"
    time_filter: str  # "date" (date_geq/date_leq) or "datetime" (datetime_geq/datetime_lt)
    metrics: tuple[Metric, ...]
    # Extra dimensions to group by and then sum over (for example per-bucket storage).
    extra_dims: tuple[str, ...] = field(default_factory=tuple)


CATALOG: tuple[Dataset, ...] = (
    Dataset(
        key="http",
        node="httpRequests1dGroups",
        scope="zone",
        time_filter="date",
        metrics=(
            Metric("http_requests", "HTTP requests (all zones)", "sum.requests", "count"),
            Metric("http_bytes", "Edge bandwidth (all zones)", "sum.bytes", "bytes"),
            Metric("http_cached_bytes", "Cached bandwidth (all zones)", "sum.cachedBytes", "bytes"),
        ),
    ),
    Dataset(
        key="dns",
        node="dnsAnalyticsAdaptiveGroups",
        scope="zone",
        time_filter="datetime",
        metrics=(Metric("dns_queries", "DNS queries (all zones)", "count", "count"),),
    ),
    Dataset(
        key="workers",
        node="workersInvocationsAdaptive",
        scope="account",
        time_filter="datetime",
        metrics=(
            Metric("workers_requests", "Workers requests", "sum.requests", "count"),
            Metric("workers_subrequests", "Workers subrequests", "sum.subrequests", "count"),
            Metric("workers_cpu_us", "Workers CPU time (microseconds)", "sum.cpuTimeUs", "count"),
        ),
    ),
    Dataset(
        key="durable_objects",
        node="durableObjectsInvocationsAdaptiveGroups",
        scope="account",
        time_filter="date",
        metrics=(Metric("do_requests", "Durable Objects requests", "sum.requests", "count"),),
    ),
    Dataset(
        key="kv",
        node="kvOperationsAdaptiveGroups",
        scope="account",
        time_filter="date",
        metrics=(Metric("kv_operations", "KV operations", "sum.requests", "count"),),
    ),
    Dataset(
        key="r2_operations",
        node="r2OperationsAdaptiveGroups",
        scope="account",
        time_filter="datetime",
        metrics=(Metric("r2_operations", "R2 operations", "sum.requests", "count"),),
    ),
    Dataset(
        key="r2_storage",
        node="r2StorageAdaptiveGroups",
        scope="account",
        time_filter="datetime",
        extra_dims=("bucketName",),
        metrics=(
            Metric(
                "r2_stored_bytes",
                "R2 stored bytes (sum of per-bucket daily max)",
                "max.payloadSize",
                "bytes",
                "level",
            ),
            Metric(
                "r2_objects",
                "R2 objects (sum of per-bucket daily max)",
                "max.objectCount",
                "count",
                "level",
            ),
        ),
    ),
    Dataset(
        key="d1",
        node="d1AnalyticsAdaptiveGroups",
        scope="account",
        time_filter="date",
        metrics=(
            Metric("d1_rows_read", "D1 rows read", "sum.rowsRead", "count"),
            Metric("d1_rows_written", "D1 rows written", "sum.rowsWritten", "count"),
        ),
    ),
    Dataset(
        key="ai_gateway",
        node="aiGatewayRequestsAdaptiveGroups",
        scope="account",
        time_filter="datetime",
        metrics=(Metric("ai_gateway_requests", "AI Gateway requests", "count", "count"),),
    ),
)


def all_metrics() -> dict[str, Metric]:
    """Every metric in the catalog, keyed by its stable id."""
    return {m.key: m for ds in CATALOG for m in ds.metrics}
