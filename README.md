# cf-usage-forecast

Pulls a Cloudflare account's daily usage from the GraphQL Analytics API, tests each
series for a trend, forecasts the next 12 months with prediction intervals, and writes
a self-contained HTML report (plus Markdown, PNG charts and CSVs).

Local command-line tool (Python 3.14, uv). Read-only: it issues REST `GET`s and GraphQL
queries to `api.cloudflare.com` and nothing else. Default account: **JSherron Test
Account**.

## Quick start

```bash
uv sync
make demo                       # synthetic data, no API calls: output/demo/report.html
uv run cf-usage-forecast run    # live: needs a token (below); output/<date>/report.html
```

Other commands:

```bash
uv run cf-usage-forecast run --only http workers r2_storage   # some datasets
uv run cf-usage-forecast run --account-name "Other Account"
uv run cf-usage-forecast analyze output/2026-12-29/usage.csv  # re-run stats offline
uv run cf-usage-forecast run --horizon 180 --max-days 365
make verify                                                   # lint + tests
```

Output (gitignored, it contains account data): `report.html` (charts embedded),
`report.md`, `charts/*.png`, `usage.csv` (raw daily series), `forecast.csv` (daily
median and 80%/95% bands), `status.json` (per-dataset result).

## API token

Create a **user API token** (dashboard: My Profile, API Tokens, Create Token, Custom
token) with only:

| Scope | Permission |
| --- | --- |
| Account, Account Analytics | Read |
| Zone, Analytics | Read |
| Zone, Zone | Read (lists the zones to sum HTTP and DNS usage) |

Account resources: include JSherron Test Account. Zone resources: all zones from that
account. Then either export `CLOUDFLARE_API_TOKEN`, or copy
`secrets/cloudflare-api-token.example` to `secrets/cloudflare-api-token`, put the
token on the first line and `chmod 600` it. The tool refuses a token file other users
can read, and never prints the token. `CLOUDFLARE_ACCOUNT_ID` overrides the account
name lookup.

## What it collects

`src/cf_usage_forecast/catalog.py` lists the datasets: HTTP requests and bandwidth
(`httpRequests1dGroups`, summed over zones), DNS queries, Workers requests, subrequests
and CPU time, Durable Objects, KV, R2 operations and storage, D1 rows, AI Gateway
requests.

For each dataset the collector first asks the GraphQL **Settings** node what this token
can read (`enabled`, `availableFields`, `notOlderThan`, `maxDuration`, `maxPageSize`),
then requests only the fields that exist, over the full retention window, in chunks no
wider than `maxDuration`. Today (partial) is never included. A dataset that is disabled
or errors is skipped and its exact reason appears in the report; it does not stop the
others. Guards: a page that hits the row limit is an error (no silent truncation); a
missing field in a response row is an error (never read as zero); zones with different
retention are summed only over the range every zone covers (otherwise the zones with
longer retention would look like growth).

Unverified until the first live run: the node and field names in the catalog come from
the public docs and were not yet tested against this account. The Settings check and
the per-dataset error report make any mismatch visible and specific.

## Statistical method

Per metric, on log(1 + daily value):

1. **Outliers.** Weekday-aware Hampel filter: 7-day centered median plus a per-weekday
   effect, then 3.5 robust standard deviations. Flagged days are replaced by the
   expected value for fitting and shown as x on the charts.
2. **Models.** Seasonal naive (weekly random walk; the benchmark). Recent level (weekday
   bootstrap, no trend in the median, plus a zero-centered drift sized by the Theil-Sen
   slope uncertainty). ETS(A, Ad, A): damped additive trend, weekly seasonality,
   bootstrapped residuals (statsmodels). Robust trend: Theil-Sen slope, weekday
   profile, one-week moving-block bootstrap of residuals, slope drawn from its 95%
   interval.
3. **Selection.** Rolling-origin cross-validation (up to 4 folds, 7 to 28 days ahead),
   scored by MASE. Models that beat the benchmark and are within 5% of the best are
   combined with equal weight (simulated paths pooled). When the horizon is longer than
   the history, the robust trend is always added as a hedge, because a 28-day
   validation cannot tell whether growth lasts a year.
4. **Spikes.** Outlier days return in the simulation as jumps at the historical rate
   and size, so intervals allow for the next attack or launch day.
5. **Intervals and totals.** 2,000 simulated paths. Bands are path quantiles; the
   12-month total and its interval are quantiles of path sums, which keeps the
   correlation between days (summing daily quantiles would understate the spread).
   Charts show bands of each path's 7-day mean.
6. **Trend test.** Weekly totals (full weeks, at least 8) remove the weekday cycle.
   Mann-Kendall (Kendall tau against time) for significance, Theil-Sen for the
   annualized growth rate and its 95% interval.
7. **Confidence tier.** none (< 28 days of history, no forecast), low (< 90), moderate
   (< 365), good (365 or more). Yearly seasonality is not modeled: that needs two years.

### Validation (synthetic, Dec 29, 2026)

Coverage of the forecast-total intervals on generated series with known growth (-30%
to +80% a year), weekly cycle, noise and random spikes. 40 trials per row, so each
figure has a sampling error of about 7 points.

| History | Horizon | Scenario | Spikes/yr | 80% band | 95% band |
| --- | --- | --- | --- | --- | --- |
| 180 d | 60 d | growth continues | 0 | 0.88 | 0.90 |
| 180 d | 60 d | growth continues | 2 | 0.65 | 0.80 |
| 180 d | 60 d | growth continues | 6 | 0.70 | 0.88 |
| 365 d | 365 d | growth continues | 2 | 0.88 | 1.00 |
| 90 d | 365 d | growth continues | 2 | 0.90 | 1.00 |
| 90 d | 365 d | growth stops at the forecast start | 2 | 0.95 | 1.00 |

Short horizons with spikes run slightly narrow (a spike-free history cannot reveal the
spike rate); long horizons from short histories run wide, by design. The 90-day rows include the long-horizon hedge; in an earlier measurement without it,
80% coverage was 0.57 when growth continued. `tests/test_stats.py` keeps a 40-trial
calibration check (80% band
must cover 65% to 97%). Real usage has events no model has seen (launches, migrations,
customer churn): read a 12-month forecast from a few months of data as "where the
recent trend leads, with honest uncertainty", not a prediction.

## Layout

- `src/cf_usage_forecast/client.py`: token loading, read-only REST and GraphQL client
- `catalog.py`: datasets and metrics; `collect.py`: Settings discovery and paging
- `stats.py`: cleaning, models, cross-validation, simulation, trend test
- `report.py`: charts and the HTML and Markdown report; `synth.py`: synthetic data
- `tests/`: offline tests (mock HTTP transport, synthetic series)
