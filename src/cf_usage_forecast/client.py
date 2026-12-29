"""Read-only Cloudflare API client: GraphQL Analytics plus two REST list calls.

Only GET (REST) and POST to /graphql (queries only) are issued, and only to
api.cloudflare.com. The token is never logged or included in error messages.
"""

from __future__ import annotations

import os
import re
import stat
import time
from pathlib import Path
from typing import Any

import httpx

API = "https://api.cloudflare.com/client/v4"
TOKEN_ENV = "CLOUDFLARE_API_TOKEN"
TOKEN_FILE = Path(__file__).resolve().parents[2] / "secrets" / "cloudflare-api-token"


_SECRETISH = (
    (re.compile(r"(?i)bearer\s+\S+"), "Bearer <redacted>"),
    (re.compile(r"\b[0-9a-f]{32}\b"), "<id>"),  # account and zone IDs are sensitive
)


def redact(text: str) -> str:
    for pat, sub in _SECRETISH:
        text = pat.sub(sub, text)
    return text


class ApiError(RuntimeError):
    """Every message is redacted: no tokens, no 32-hex account or zone IDs."""

    def __init__(self, msg: str):
        super().__init__(redact(str(msg)))


def load_token(path: Path = TOKEN_FILE) -> str:
    token = os.environ.get(TOKEN_ENV, "").strip()
    if token:
        return token
    try:
        fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        fd = None
    except OSError as e:
        raise ApiError(f"cannot open {path}: {e.strerror}") from None
    if fd is not None:
        with os.fdopen(fd) as f:  # check the file we actually read, not a second lookup
            st = os.fstat(f.fileno())
            if st.st_mode & (stat.S_IRWXG | stat.S_IRWXO) or st.st_uid != os.getuid():
                raise ApiError(f"{path} must be owned by you with mode 0600; run: chmod 600 {path}")
            lines = [ln.strip() for ln in f.read().splitlines()]
        token = next((ln for ln in lines if ln and not ln.startswith("#")), "")
        if token and not token.startswith("PASTE-"):
            return token
    raise ApiError(
        f"No API token. Set {TOKEN_ENV} or put the token in {path} (mode 0600). "
        "See README.md, 'API token'."
    )


class Client:
    def __init__(
        self,
        token: str,
        *,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 3,
        sleep=time.sleep,
    ):
        self._http = httpx.Client(
            base_url=API,
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            timeout=httpx.Timeout(60.0, connect=10.0),
            transport=transport,
        )
        self._retries = max_retries
        self._sleep = sleep

    def close(self) -> None:
        self._http.close()

    def _send(self, method: str, url: str, **kw: Any) -> dict:
        assert method in ("GET", "POST")
        last: Exception | None = None
        for attempt in range(self._retries + 1):
            try:
                r = self._http.request(method, url, **kw)
            except httpx.TransportError as e:  # network blip: retry
                last = e
            else:
                if r.status_code == 429 or r.status_code >= 500:
                    last = ApiError(f"{method} {url}: HTTP {r.status_code}")
                else:
                    try:
                        body = r.json()
                    except ValueError as e:
                        raise ApiError(f"{method} {url}: HTTP {r.status_code}, not JSON") from e
                    if r.status_code >= 400 and not body.get("errors"):
                        raise ApiError(f"{method} {url}: HTTP {r.status_code}")
                    return body
            if attempt < self._retries:
                self._sleep(min(2**attempt, 10))
        raise ApiError(f"{method} {url}: gave up after {self._retries + 1} attempts ({last})")

    # ---- REST (read-only lists) -------------------------------------------------

    def _list(self, path: str, params: dict[str, Any]) -> list[dict]:
        out: list[dict] = []
        page = 1
        while True:
            body = self._send("GET", path, params={**params, "page": page, "per_page": 50})
            if not body.get("success"):
                raise ApiError(f"GET {path}: {_errors(body)}")
            if "result" not in body or "result_info" not in body:
                raise ApiError(f"GET {path}: response missing result or result_info")
            out.extend(body["result"])
            info = body["result_info"]
            # total_pages is not on every list endpoint (List Accounts documents
            # total_count). Neither present is an error, never "done".
            total = info.get("total_pages")
            if total is None and info.get("total_count") is not None:
                per = int(info.get("per_page") or 50)
                total = max(1, -(-int(info["total_count"]) // per))
            if total is None:
                raise ApiError(f"GET {path}: result_info has neither total_pages nor total_count")
            if page >= total:
                return out
            page += 1

    def accounts(self) -> list[dict]:
        return self._list("/accounts", {})

    def zones(self, account_id: str) -> list[dict]:
        return self._list("/zones", {"account.id": account_id})

    # ---- GraphQL ----------------------------------------------------------------

    def graphql(self, query: str, variables: dict[str, Any]) -> tuple[dict, list[str]]:
        """Run a query. Returns (data, warnings). Any GraphQL error raises."""
        body = self._send("POST", "/graphql", json={"query": query, "variables": variables})
        if body.get("errors"):
            raise ApiError(_errors(body))
        if "data" not in body or body["data"] is None:
            raise ApiError("GraphQL response has no data")
        warnings = [
            redact(w.get("message", str(w)) if isinstance(w, dict) else str(w))
            for w in (body.get("extensions") or {}).get("warnings") or []
        ]
        return body["data"], warnings


def _errors(body: dict) -> str:
    errs = body.get("errors") or []
    return "; ".join(str(e.get("message", e)) if isinstance(e, dict) else str(e) for e in errs)
