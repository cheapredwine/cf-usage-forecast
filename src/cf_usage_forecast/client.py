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
SECRETS = Path(__file__).resolve().parents[2] / "secrets"
TOKEN_FILE = SECRETS / "cloudflare-api-token"
ACCOUNT_ENV = "CLOUDFLARE_ACCOUNT_ID"
ACCOUNT_FILE = SECRETS / "cloudflare-account-id"


_SECRETISH = (
    (re.compile(r"(?i)bearer\s+\S+"), "Bearer <redacted>"),
    (re.compile(r"\b[0-9a-f]{32}\b"), "<id>"),  # account and zone IDs are sensitive
)


_KNOWN: set[str] = set()  # the live token, registered by Client, redacted verbatim


def redact(text: str) -> str:
    """Remove the live token, any bearer token and any 32-hex ID from text."""
    for secret in _KNOWN:
        text = text.replace(secret, "<redacted>")
    for pat, sub in _SECRETISH:
        text = pat.sub(sub, text)
    return text


class ApiError(RuntimeError):
    """Every message is redacted: no tokens, no 32-hex account or zone IDs."""

    def __init__(self, msg: str):
        super().__init__(redact(str(msg)))


def _read_private(path: Path) -> str | None:
    """First non-comment line of a private regular file you own, or None if absent."""
    try:
        # Nonblocking so a FIFO cannot hang the open; no symlinks.
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK | getattr(os, "O_NOFOLLOW", 0))
    except FileNotFoundError:
        return None
    except OSError as e:
        raise ApiError(f"cannot open {path}: {e.strerror}") from None
    with os.fdopen(fd) as f:  # check the file we actually read, not a second lookup
        st = os.fstat(f.fileno())
        if not stat.S_ISREG(st.st_mode):
            raise ApiError(f"{path} is not a regular file")
        if st.st_mode & (stat.S_IRWXG | stat.S_IRWXO) or st.st_uid != os.getuid():
            raise ApiError(f"{path} must be owned by you with mode 0600; run: chmod 600 {path}")
        try:
            lines = [ln.strip() for ln in f.read(4096).splitlines()]
        except OSError, UnicodeDecodeError:
            raise ApiError(f"cannot read {path}") from None
    return next((ln for ln in lines if ln and not ln.startswith("#")), "")


def load_account_id(path: Path | None = None) -> str | None:
    """CLOUDFLARE_ACCOUNT_ID, else secrets/cloudflare-account-id, else None."""
    path = path or ACCOUNT_FILE  # looked up at call time so tests can redirect it
    value = os.environ.get(ACCOUNT_ENV, "").strip() or _read_private(path)
    if not value:
        return None
    if not re.fullmatch(r"[0-9a-f]{32}", value):
        raise ApiError(f"account ID from {ACCOUNT_ENV} or {path} is not 32 lowercase hex")
    return value


def load_token(path: Path | None = None) -> str:
    """Return the API token from CLOUDFLARE_API_TOKEN or the private token file."""
    path = path or TOKEN_FILE
    token = os.environ.get(TOKEN_ENV, "").strip()
    if token:
        return token
    token = _read_private(path)
    if token and not token.startswith("PASTE-"):
        return token
    raise ApiError(
        f"No API token. Set {TOKEN_ENV} or put the token in {path} (mode 0600). "
        "See README.md, 'API token'."
    )


class Client:
    """Small read-only Cloudflare API client (two REST lists and GraphQL queries)."""

    def __init__(
        self,
        token: str,
        *,
        transport: httpx.BaseTransport | None = None,
        max_retries: int = 3,
        sleep=time.sleep,
    ):
        if len(token) >= 8:
            _KNOWN.add(token)
        self._http = httpx.Client(
            base_url=API,
            headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
            timeout=httpx.Timeout(60.0, connect=10.0),
            transport=transport,
        )
        self._retries = max_retries
        self._sleep = sleep

    def close(self) -> None:
        """Close the HTTP connection pool."""
        self._http.close()

    def _send(self, method: str, url: str, **kw: Any) -> dict:
        # The whole request surface: two REST lists and GraphQL. Nothing else is callable.
        """Send one allowed request, retrying network errors, 429s and 5xx.

        Only three routes exist; anything else raises before any network call.
        """
        if (method, url) not in {("GET", "/accounts"), ("GET", "/zones"), ("POST", "/graphql")}:
            raise ApiError(f"refusing {method} {url}: not a read-only route of this tool")
        if url == "/graphql":
            q = (kw.get("json") or {}).get("query")
            if not isinstance(q, str) or not q.lstrip().startswith("query"):
                raise ApiError("only GraphQL query operations are allowed")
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
        """Fetch every page of a REST list endpoint and return all items."""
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
            count = info.get("total_count")
            if total is None and count is not None:
                per = info.get("per_page")
                if not _posint(per) or not _nonneg(count):
                    raise ApiError(f"GET {path}: invalid total_count or per_page")
                total = max(1, -(-count // per))
            if not _posint(total):
                raise ApiError(f"GET {path}: result_info has no valid total_pages or total_count")
            if page >= total:
                # Only when pages were derived from total_count (List Accounts); on
                # endpoints with total_pages, total_count may not match a filtered list.
                if info.get("total_pages") is None and len(out) != count:
                    raise ApiError(f"GET {path}: got {len(out)} items, expected {count}")
                return out
            page += 1

    def accounts(self) -> list[dict]:
        """Accounts this token can see (GET /accounts)."""
        return self._list("/accounts", {})

    def zones(self, account_id: str) -> list[dict]:
        """Zones in one account (GET /zones?account.id=...)."""
        return self._list("/zones", {"account.id": account_id})

    # ---- GraphQL ----------------------------------------------------------------

    def graphql(self, query: str, variables: dict[str, Any]) -> tuple[dict, list[str]]:
        """Run a query. Returns (data, warnings). Any GraphQL error raises."""
        if not query.lstrip().startswith("query"):
            raise ApiError("only GraphQL query operations are allowed")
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
    """Join the error messages of an API response into one string."""
    errs = body.get("errors") or []
    return "; ".join(str(e.get("message", e)) if isinstance(e, dict) else str(e) for e in errs)


def _posint(v: object) -> bool:
    """True for a positive int (not a bool)."""
    return isinstance(v, int) and not isinstance(v, bool) and v > 0


def _nonneg(v: object) -> bool:
    """True for a non-negative int (not a bool)."""
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0
