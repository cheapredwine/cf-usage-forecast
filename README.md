# cf-usage-forecast

> ⚠️ **NOT OFFICIAL CLOUDFLARE.** Not affiliated with or endorsed by Cloudflare, Inc.
> NO WARRANTIES, EXPRESS OR IMPLIED. Effectively untested demo code — read everything
> and dry-run before you run. You assume all risk. See [DISCLAIMER.md](./DISCLAIMER.md).

Pulls a Cloudflare account's daily usage from the GraphQL Analytics API, tests each
series for a trend, forecasts the next 12 months with prediction intervals, and writes
a self-contained HTML report (plus Markdown, PNG charts and CSVs).

Local command-line tool (Python 3.14, uv). Read-only: the client allows exactly three
routes on `api.cloudflare.com` (`GET /accounts`, `GET /zones`, `POST /graphql` with
query operations only) and refuses anything else. The account to read comes from the
configured account ID (see "API token") or `--account-name`; there is no default.

Using an AI agent? Point it at [AGENT_GUIDE.md](./AGENT_GUIDE.md): setup, commands,
output files and how to read the report, in one file.

## Quick start

```bash
uv sync
make demo                       # synthetic data, no API calls: output/demo-<timestamp>/
uv run cf-usage-forecast run    # live: needs a token (below); output/<timestamp>/report.html
```

Other commands:

```bash
uv run cf-usage-forecast run --only http workers r2_storage   # some datasets
uv run cf-usage-forecast run --account-name "Example Account"
uv run cf-usage-forecast analyze output/<run>/usage.csv       # re-run stats offline
uv run cf-usage-forecast run --horizon 180 --max-days 365
make verify                                                   # lint + tests
make calibrate                                                # validation table
```

Every run writes to a new timestamped folder under `output/` (an explicit `--out` must
be new or empty, and is claimed atomically), so runs never overwrite, mix or delete
each other's files. Output (gitignored, it
contains account data): `report.html` (charts embedded),
`report.md`, `charts/*.png`, `usage.csv` (raw daily series), `forecast.csv` (daily
median and 80%/95% bands), `status.json` (per-dataset result).

## How it works (a five-minute tour)

This is a demo: it shows one sound way to turn Cloudflare analytics into a usage
forecast, not a billing-grade prediction. The pipeline has four steps, one module each:

```text
  catalog.py        collect.py               stats.py                 report.py
  what to read  ->  read it from the    ->   clean, test, model,  ->  charts and an
  (datasets and     GraphQL Analytics        simulate 2,000           HTML/Markdown
   metrics)         API, one series          possible futures         report
                    per metric per day       per metric
```

1. **Collect** (`collect.py`, using `client.py`). For each dataset in `catalog.py`,
   ask the API how far back this token may read, then fetch daily totals in chunks.
   Result: one daily series per metric, saved as `usage.csv`.
2. **Find the current level** (`stats.last_regime_start`). Demo and test traffic tends
   to jump between levels rather than grow smoothly. The forecast only uses data since
   the last big jump, so one old burst of traffic does not look like a trend.
3. **Pick models by testing them** (`stats.cross_validate`). Four simple models each
   forecast the last few weeks from the data before them; the ones that beat a naive
   "same as last week" forecast are kept.
4. **Simulate the future** (`stats.forecast`). The kept models generate 2,000 possible
   next years each day at a time. The middle of those futures is the forecast; the
   spread is the range (80% and 95%). A guardrail drops any model whose futures run
   past 10x the busiest day seen.
5. **Report** (`report.py`). One chart per metric plus a summary table, embedded in a
   single `report.html`.

Read `stats.forecast` top to bottom to follow a single metric through steps 2 to 4.
Every module starts with a short explanation, and every function has a docstring. The
"Statistical method" section below gives the exact rules and how well they hold up.

## API token

Create an **Account API token** (dashboard: Manage account, Settings, Access
management, Account API tokens, Create token) with two permission policies:

| Policy scope | Permissions |
| --- | --- |
| Entire Account | Account Analytics: Read |
| All Domains (or Specified Domains) | Analytics: Read, Zone: Read |

Permission names can differ slightly between the account and user token screens. Then
put the values in the gitignored `secrets/` folder (or the environment):

| Value | File (mode 0600, first line) | Environment |
| --- | --- | --- |
| Token | `secrets/cloudflare-api-token` | `CLOUDFLARE_API_TOKEN` |
| Account ID | `secrets/cloudflare-account-id` | `CLOUDFLARE_ACCOUNT_ID` |

With an account ID set, the tool does not need to list accounts (account tokens may not
be able to). Without one, it looks the account up by `--account-name`. The tool refuses
secret files other users can read and never prints the token. Tests never read
`secrets/`.

## What it collects

`src/cf_usage_forecast/catalog.py` lists the datasets: HTTP requests and bandwidth
(`httpRequests1dGroups`, summed over zones), DNS queries, Workers requests, subrequests
and CPU time, Durable Objects, KV, R2 operations and storage (the sum of each bucket's
daily maximum, labeled as such), D1 rows, AI Gateway requests.

For each dataset the collector first asks the GraphQL **Settings** node what this token
can read (`enabled`, `availableFields`, `notOlderThan`, `maxDuration`, `maxPageSize`,
`maxNumberOfFields`), then requests only the listed fields (if Settings lists none, it
requests all and says so in the report), over the retention window (one day of margin
inside `notOlderThan`, capped by `--max-days`, default 730), in chunks no wider than
`maxDuration`. Today (partial) is never included. A dataset that is disabled
or errors is skipped and its exact reason appears in the report; it does not stop the
others. Guards: a page that reaches the row limit is an error (no silent truncation); a
missing, non-numeric, negative or non-finite value, or a row dated outside the request,
is an error (never read as zero); Settings without `maxPageSize` is an error; error
text is redacted (tokens and 32-hex IDs) before it is printed or saved; zones with different
retention are summed only over the range every zone covers, and only that range is
requested (otherwise the zones with longer retention would look like growth).

Unverified until the first live run: the node and field names in the catalog come from
the public docs and were not yet tested against this account. The Settings check and
the per-dataset error report make any mismatch visible and specific.

## Statistical method

Per metric, on log(1 + daily value):

1. **Outliers.** Weekday-aware Hampel filter: 7-day centered median plus a per-weekday
   effect, then 3.5 robust standard deviations. Flagged days are replaced by the
   expected value for fitting and shown as x on the charts.
2. **Level shifts.** Usage often jumps between levels (a demo starts, a test ends)
   instead of trending. Binary segmentation on the 7-day rolling median (complete weeks
   only, so a weekly on/off cycle is not a shift) tries split points (both sides 21
   days or more) in order of how well two means separate the series, and takes the
   first where a local "line plus step" fit, within 21 days of the break, measures a
   step of at least a factor of e (about 2.7x) and 3 robust noise SDs with the local
   trend removed, leaving under 35% of a straight line's error. The size is judged
   only locally, because a slope against the jump can hide it from any whole-series
   comparison. This keeps a steady ramp (even +300% a year) from being cut into steps
   while finding staircases, a late jump after a long ramp, and jumps against a slope.
   Steps of 5x or more are found reliably; under heavy day-to-day noise a 4x step is
   missed now and then and a step near 3x more often than not, in which case the
   forecast fits older data. Models and the trend test use only the current
   regime, widened to 28 days if the shift is newer. The 28-day and 80%-observed
   coverage rules apply to that window.
3. **Models.** Seasonal naive (weekly random walk; the benchmark). Recent level (weekday
   bootstrap, no trend in the median, plus a zero-centered drift sized by the Theil-Sen
   slope uncertainty). ETS(A, Ad, A): damped additive trend, weekly seasonality,
   bootstrapped residuals (statsmodels). Robust trend: Theil-Sen slope, weekday
   profile, one-week moving-block bootstrap of residuals, slope drawn from a normal
   fitted to its 95% interval and pivoted at mid-history (so uncertainty grows with
   distance from the data).
4. **Selection.** Rolling-origin cross-validation (up to 4 folds, 7 to 28 days ahead),
   scored by MASE; outlier cleaning and level-shift detection run on each fold's
   training prefix only, and holdouts are scored as observed. An ETS fit that does not converge is dropped. The long-horizon hedge
   (below) is added only when the robust trend scores within 25% of the best model. Models that beat the benchmark and are within 5% of the best are
   combined with equal weight (simulated paths pooled). When the horizon is longer than
   the history, some model beat the benchmark and the robust trend is competitive, it is
   added as a hedge, because a 28-day
   validation cannot tell whether growth lasts a year.
5. **Spikes.** Outlier days return in the simulation as jumps, at a Jeffreys estimate
   of the historical rate ((k + 0.5) / (n + 1)) and a bootstrapped historical size. A
   history with no spikes has no sizes to draw from, so it gets no jump risk.
6. **Intervals and totals.** About 2,000 simulated paths, split evenly across the
   combined models. Bands are path quantiles; the 12-month total and its interval are
   quantiles of path sums, which keeps the correlation between days (adding daily
   quantiles would assume every day lands on the same quantile).
   Charts show bands of each path's 7-day mean. No simulated day may exceed 10x the
   highest day in the modeled window (in usage units). Each model's final paths, spikes
   included, are checked: a model with more than 5% of its days above the cap is dropped
   (it is extrapolating, not following the data), and the report says so. If no model
   beats the benchmark, the forecast falls back to the recent level, not the
   benchmark's weekly random walk, which compounds every historical swing over a year.
   If every model, the fallback included, breaks the cap, there is no forecast.
7. **Trend test.** On the modeled regime only (after the last level shift). Weekly
   totals (full weeks, at least 13) remove the weekday cycle.
   Mann-Kendall (Kendall tau against time) for significance, Theil-Sen for the
   annualized growth rate and its 95% interval. Neither corrects for autocorrelation
   between weeks, so treat p-values near 0.05 as borderline.
8. **Confidence tier.** By observed days, not span: none (< 28 observed days, or under
   80% of the span observed; no forecast), low (< 90), moderate (< 365), good (365 or
   more). The History column shows observed of span when they differ. Yearly seasonality is not modeled: that needs two years.

### Validation (synthetic, Dec 29, 2026)

Coverage of the forecast-total intervals on generated series with known growth (-30%
to +80% a year), weekly cycle, noise and independent random spikes. 40 trials per row,
so each figure has a sampling error of about 7 points. Reproduce with
`uv run python scripts/calibrate.py`.

| History | Horizon | Scenario | Spikes/yr | 80% band | 95% band |
| --- | --- | --- | --- | --- | --- |
| 180 d | 60 d | growth continues | 0 | 0.78 | 0.90 |
| 180 d | 60 d | growth continues | 2 | 0.62 | 0.75 |
| 180 d | 60 d | growth continues | 6 | 0.72 | 0.88 |
| 365 d | 365 d | growth continues | 2 | 0.90 | 1.00 |
| 90 d | 365 d | growth continues | 2 | 0.90 | 1.00 |
| 90 d | 365 d | growth stops at the forecast start | 2 | 0.93 | 0.97 |

Short horizons with rare spikes run narrow: a history without spikes cannot reveal
spike risk, and one spike more or less moves a 60-day total a lot. Long horizons from
short histories run wide, by design. Without the long-horizon hedge, 80% coverage for
the 90-day "growth continues" row was 0.57. Tests keep two calibration checks (60-day
and 365-day totals) and fail if coverage collapses.

Real-data lesson (Dec 29, 2026): the first live run on a demo account produced 12-month
totals far beyond the run rate, because its series jump between levels and the
synthetic validation had none. The level-shift, hedge-gate, fallback and cap rules came
from that run; `tests/test_stats.py` reproduces its shapes. Offline CSVs with missing days are put back on a daily calendar and the gaps
filled with the last observation (never scored in cross-validation).

Real usage has events no model has seen (launches, migrations, churn). Read a 12-month
forecast from a few months of data as "where the recent trend leads, with honest
uncertainty", not a prediction.

## Layout

- `src/cf_usage_forecast/client.py`: token loading, read-only REST and GraphQL client
- `catalog.py`: datasets and metrics; `collect.py`: Settings discovery and paging
- `stats.py`: cleaning, models, cross-validation, simulation, trend test
- `report.py`: charts and the HTML and Markdown report; `synth.py`: synthetic data
- `tests/`: offline tests (mock HTTP transport, synthetic series)
- `scripts/calibrate.py`: reproduces the validation table
