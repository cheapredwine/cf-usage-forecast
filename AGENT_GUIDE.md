# Agent guide: cf-usage-forecast

This file is for AI coding agents (and people) who need to **use** this tool: set it
up, run it, read its output, and make small changes safely. It is self-contained; you
do not need to read the rest of the repo first. Contributor rules for changing the code
are in `AGENTS.md`; the statistical details are in `README.md`, "Statistical method".

## What it does, in one paragraph

A read-only Python command-line tool. It pulls one Cloudflare account's daily usage
(HTTP requests and bandwidth, DNS queries, Workers, Durable Objects, KV, R2, D1, AI
Gateway) from the Cloudflare GraphQL Analytics API, tests each series for a trend, and
forecasts the next 12 months with 80% and 95% ranges. It writes a single-file HTML
report with charts, plus Markdown and CSV files. It is a demo: honest about
uncertainty, not billing-grade.

## Ground rules (read before running anything)

- **Read-only.** The tool can only call `GET /accounts`, `GET /zones` and GraphQL
  queries (`POST /graphql`) on `api.cloudflare.com`. It cannot change anything in the
  account. Do not add other calls.
- **Never print, log, or paste the API token.** Never `cat` files in `secrets/`. Check
  that a secret file exists with `ls -l secrets/`, not by reading it.
- **Account and zone IDs are sensitive.** Do not echo them into chat, docs, code,
  tests, or commit messages. The tool redacts them in its own errors.
- **Never commit `output/` or real files in `secrets/`.** Both are gitignored; keep it
  that way. `output/` holds the account's usage data.
- The user (not the agent) creates API tokens. If a token is missing, stop and give
  the user the steps in "Setup" below.

## Setup

Requirements: macOS or Linux, [uv](https://docs.astral.sh/uv/), Python 3.14 (uv
installs it).

```bash
cd cf-usage-forecast
uv sync
```

Credentials (only for live runs; `demo` and `analyze` need none):

1. The user creates an **Account API token** in the Cloudflare dashboard (Manage
   account, Settings, Access management, Account API tokens) with two permission
   policies:
   - scope **Entire Account**: Account Analytics: Read
   - scope **All Domains** (or Specified Domains): Analytics: Read, Zone: Read
2. The token goes on the first line of `secrets/cloudflare-api-token` (mode 0600), or
   in the `CLOUDFLARE_API_TOKEN` environment variable. A safe way for the user to save
   it from the clipboard: `umask 077; pbpaste > secrets/cloudflare-api-token`.
3. The 32-character account ID goes on the first line of
   `secrets/cloudflare-account-id` (mode 0600), or in `CLOUDFLARE_ACCOUNT_ID`. Without
   an ID, pass `--account-name "<exact account name>"` instead (some account tokens
   cannot list accounts, so the ID is the reliable option).

The tool refuses secret files that other users can read and tells you the `chmod 600`
fix.

## Commands

All commands run from the repo root. Each run writes to a **new** timestamped folder
under `output/` and prints the path of `report.html` as its last line.

| Goal | Command | API calls |
| --- | --- | --- |
| Try it with no credentials | `uv run cf-usage-forecast demo` | none |
| Full live run | `uv run cf-usage-forecast run` | yes |
| Only some datasets | `uv run cf-usage-forecast run --only http workers` | yes |
| Shorter forecast | `uv run cf-usage-forecast run --horizon 90` | yes |
| Re-run the statistics on saved data | `uv run cf-usage-forecast analyze output/<run>/usage.csv` | none |
| Check the code (lint and tests) | `make verify` | none |
| Re-measure forecast calibration | `make calibrate` (about 30 seconds) | none |

Dataset names for `--only`: `http`, `dns`, `workers`, `durable_objects`, `kv`,
`r2_operations`, `r2_storage`, `d1`, `ai_gateway`.

Other options: `--out <empty folder>` (choose the output folder), `--max-days N` (cap
on history per dataset, default 730), `--seed N` (simulation seed, default 7).

Exit codes: `0` success; `1` the run worked but no dataset could be collected (see
`status.json`); `2` usage or API error (the message says what to fix).

A live run takes about 30 seconds. When collection finishes, stderr lists one line per
dataset: `<node>: ok: <first day> to <last day>` (possibly followed by
`; fields not available: ...`) or `<node>: skipped: <reason>`. A skipped dataset does
not stop the others.

## Output files

In each run folder:

| File | Contents |
| --- | --- |
| `report.html` | The report. Self-contained (charts embedded); open in a browser. |
| `report.md` | The same report as Markdown, charts linked from `charts/`. Easiest for an agent to read. |
| `charts/*.png` | One chart per metric plus `overview.png`. |
| `usage.csv` | Raw daily data: columns `metric, date, value`. Account data: do not commit or share. |
| `forecast.csv` | Daily forecast: `metric, date, p2.5, p10, p50, p90, p97.5` (p50 is the median; p10 to p90 is the 80% range). |
| `status.json` | Per dataset: `key, node, ok, detail, warnings` (why something was skipped). |

## Reading the report

Summary table columns in `report.md`:

| Column | Meaning |
| --- | --- |
| History | Days of data (`X of Y d` when some days were missing). |
| Last 28 d avg/day | Raw average of the last 28 days: the current run rate. |
| Trend/yr (95% CI) | Annual growth from a robust trend test on weekly totals of the current level. `n/a` if under 13 full weeks. |
| Mann-Kendall p | Trend significance; below 0.05 suggests a real trend. Treat values near 0.05 as borderline. |
| Next 365 d, median (80%) | Forecast total for flows (requests, bytes); the value on the last day for levels (stored bytes, object counts). |
| Change vs now | Forecast versus the current run rate (flows) or the latest value (levels). |
| Confidence | `low`, `moderate` or `good`, by days of data at the current level (under 90, under 365, 365 or more). `none` means not forecast. |
| Models | Which models made the forecast. |

Each metric also has notes under its chart. The ones that matter most:

- **"Level shift detected on DATE"**: usage jumped to a new level; only data since then
  is used. This is the most common reason for `low` confidence.
- **"... left out: N% of its simulated days exceeded 10x ..."**: a model was dropped
  because it extrapolated far beyond anything observed. Normal for spiky data.
- **"... falls back to the recent level (no trend)"**: no model beat a naive forecast,
  so the forecast is "stay near today's level" with a range.
- **"N% of days are zero"**: intermittent usage; read the forecast as a rough rate.

When summarizing a report for a user: lead with the confidence level and whether a
level shift was detected, give the median and the 80% range, and do not present a
`low` confidence forecast as a prediction.

## Common problems

| Message | Fix |
| --- | --- |
| `No API token. Set CLOUDFLARE_API_TOKEN or put the token in ...` | Ask the user to create and save a token (Setup, steps 1 and 2). |
| `... must be owned by you with mode 0600; run: chmod 600 ...` | Run the `chmod 600` shown. |
| `No account selected: ...` | Save the account ID (Setup, step 3) or pass `--account-name`. |
| `expected one account named '...'; token sees: ...` | Use one of the listed names exactly, or set the account ID. |
| `... Account API tokens may not be able to list accounts ...` | Set the account ID (Setup, step 3). |
| `<node>: skipped: not enabled for this token or plan` | The token lacks the permission or the plan lacks the dataset. Check the token's permissions. |
| `<node>: ok: ...; fields not available: ...` | Some fields are not on this plan; the rest of the dataset was read. No action needed. |
| `... already exists and is not empty; choose a new --out` | Pick a new folder, or omit `--out`. |

## Making changes

- **Add a dataset:** add a `Dataset` entry to `CATALOG` in
  `src/cf_usage_forecast/catalog.py` (GraphQL node name, `account` or `zone` scope,
  `date` or `datetime` filter, metrics). The collector checks every field against the
  API's Settings node before querying, so a wrong field name shows up as a skipped
  field in the report instead of a crash. Then run `make verify` and a live
  `run --only <key>`.
- **Change the statistics:** read `stats.forecast` top to bottom first. Rerun
  `make verify` and `make calibrate`, and update the README tables if numbers change.
- **Tests never touch the network or the real `secrets/` folder** (`tests/conftest.py`
  redirects it). Keep it that way.
- Code map: `client.py` (API access and secrets), `catalog.py` (what to read),
  `collect.py` (paging and validation), `stats.py` (cleaning, models, forecast),
  `report.py` (charts and report), `cli.py` (commands), `synth.py` (demo data).
