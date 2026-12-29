# cf-usage-forecast

Local Python CLI: Cloudflare GraphQL Analytics usage pull, trend test and 12-month
forecast with charts. Not a Worker (the Workers to Access default does not apply).
Public Cloudflare API only. **Public** GitHub repo `cheapredwine/cf-usage-forecast`:
everything committed is world-readable. MIT license, DISCLAIMER.md and README banner
(canonical text, keep verbatim). CI: `.github/workflows/verify.yml` runs `make verify`.

To use (not change) the tool, read `AGENT_GUIDE.md`. Keep it in sync when commands,
options, output files or report columns change.

## Scope

This is a **demo** (Jason, Dec 29, 2026): readable, documented and honest about
uncertainty, not high fidelity. Prefer clarity over statistical refinement, keep
changes small, and timebox review rounds. Write for a reader new to the code: every
module and function gets a short docstring.

## Rules

- **Read-only.** REST `GET` and GraphQL queries to `api.cloudflare.com` only.
  `tests/test_client.py` checks the methods and host; keep it passing.
- **Never print or log the token.** It comes from `CLOUDFLARE_API_TOKEN` or
  `secrets/cloudflare-api-token` (gitignored, mode 0600).
- **Account data stays out of git.** `output/` is gitignored. No account IDs, zone IDs
  or zone names in code, tests, docs or commit messages; test fixtures use obviously
  fake hex IDs.
- **No silent defaults for missing data.** A missing response field, a page at the row
  limit or a missing `total_pages` is an error, not zero or "done".
- **Statistics changes need evidence.** Any change to `stats.py` reruns the calibration
  test, and a change in method updates README "Statistical method" and "Validation"
  with re-measured numbers.
- Toolchain: uv, ruff (lint and format), pytest. Python 3.14.

## Verify

```bash
make verify   # ruff check, ruff format --check, pytest; exit 0 = shippable
```
