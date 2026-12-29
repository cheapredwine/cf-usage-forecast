# secrets/

Real secrets live here. Everything in this folder is gitignored except this README
and `*.example` stubs.

- `cloudflare-api-token`: a read-only Cloudflare API token (see the main README,
  "API token"). Mode 0600; the tool refuses a file other users can read.
