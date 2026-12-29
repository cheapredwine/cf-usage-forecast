import os

import httpx
import pytest

from cf_usage_forecast import client as cl


def make(handler):
    return cl.Client(
        "secret-token-value", transport=httpx.MockTransport(handler), sleep=lambda s: None
    )


def test_retries_on_5xx_then_succeeds():
    calls = []

    def h(req):
        calls.append(1)
        if len(calls) < 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"data": {"ok": 1}})

    data, _ = make(h).graphql("query { x }", {})
    assert data == {"ok": 1} and len(calls) == 3


def test_graphql_errors_raise_without_leaking_token():
    def h(req):
        assert req.headers["authorization"] == "Bearer secret-token-value"
        return httpx.Response(200, json={"data": None, "errors": [{"message": "bad field"}]})

    with pytest.raises(cl.ApiError) as e:
        make(h).graphql("query { x }", {})
    assert "bad field" in str(e.value) and "secret-token-value" not in str(e.value)


def test_warnings_are_returned():
    def h(req):
        return httpx.Response(
            200, json={"data": {}, "extensions": {"warnings": [{"message": "use clientIp"}]}}
        )

    _, w = make(h).graphql("query { x }", {})
    assert w == ["use clientIp"]


def test_only_get_and_graphql_post_to_cloudflare():
    seen = []

    def h(req):
        seen.append((req.method, req.url.host, req.url.path))
        if req.url.path.endswith("/graphql"):
            return httpx.Response(200, json={"data": {}})
        return httpx.Response(
            200, json={"success": True, "result": [{"id": "a"}], "result_info": {"total_pages": 1}}
        )

    c = make(h)
    c.accounts()
    c.graphql("query { x }", {})
    assert seen == [
        ("GET", "api.cloudflare.com", "/client/v4/accounts"),
        ("POST", "api.cloudflare.com", "/client/v4/graphql"),
    ]


def test_list_without_total_pages_is_an_error():
    def h(req):
        return httpx.Response(200, json={"success": True, "result": [], "result_info": {}})

    with pytest.raises(cl.ApiError):
        make(h).accounts()


def test_token_file_must_be_private(tmp_path, monkeypatch):
    monkeypatch.delenv(cl.TOKEN_ENV, raising=False)
    f = tmp_path / "tok"
    f.write_text("abc\n")
    os.chmod(f, 0o644)
    with pytest.raises(cl.ApiError, match="chmod 600"):
        cl.load_token(f)
    os.chmod(f, 0o600)
    assert cl.load_token(f) == "abc"


def test_token_file_ignores_comments_and_placeholder(tmp_path, monkeypatch):
    monkeypatch.delenv(cl.TOKEN_ENV, raising=False)
    f = tmp_path / "tok"
    f.write_text("# note\nreal-token\n# trailing comment\n")
    os.chmod(f, 0o600)
    assert cl.load_token(f) == "real-token"
    f.write_text("PASTE-A-READ-ONLY-CLOUDFLARE-API-TOKEN-HERE\n")
    with pytest.raises(cl.ApiError, match="No API token"):
        cl.load_token(f)


def test_env_token_wins(tmp_path, monkeypatch):
    monkeypatch.setenv(cl.TOKEN_ENV, "from-env")
    assert cl.load_token(tmp_path / "missing") == "from-env"


def test_accounts_paginates_on_total_count():
    pages = []

    def h(req):
        page = int(req.url.params["page"])
        pages.append(page)
        res = [{"id": f"x{page}-{i}"} for i in range(50 if page == 1 else 10)]
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": res,
                "result_info": {"total_count": 60, "per_page": 50},
            },
        )

    assert len(make(h).accounts()) == 60 and pages == [1, 2]


def test_errors_are_redacted():
    ident = "0123456789abcdef0123456789abcdef"

    def h(req):
        return httpx.Response(
            200,
            json={
                "data": None,
                "errors": [{"message": f"no access to account {ident} with Bearer abc.def"}],
            },
        )

    with pytest.raises(cl.ApiError) as e:
        make(h).graphql("query { x }", {})
    assert ident not in str(e.value) and "abc.def" not in str(e.value)
    assert "<id>" in str(e.value)


def test_bad_pagination_metadata_is_an_error():
    def h(req):
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": [{"id": "a"}],
                "result_info": {"total_count": 60, "per_page": -1},
            },
        )

    with pytest.raises(cl.ApiError):
        make(h).accounts()


def test_short_list_against_total_count_is_an_error():
    def h(req):
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": [{"id": "a"}],
                "result_info": {"total_count": 5, "per_page": 50},
            },
        )

    with pytest.raises(cl.ApiError, match="expected 5"):
        make(h).accounts()


def test_bare_token_echoed_by_api_is_redacted():
    def h(req):
        return httpx.Response(
            200, json={"data": None, "errors": [{"message": "token secret-token-value is invalid"}]}
        )

    with pytest.raises(cl.ApiError) as e:
        make(h).graphql("query { x }", {})
    assert "secret-token-value" not in str(e.value)


def test_client_refuses_other_routes_and_mutations():
    c = make(lambda req: httpx.Response(200, json={}))
    with pytest.raises(cl.ApiError, match="refusing"):
        c._send("GET", "/user/tokens")
    with pytest.raises(cl.ApiError, match="query"):
        c.graphql("mutation { x }", {})


def test_token_path_that_is_a_fifo_is_rejected_without_hanging(tmp_path, monkeypatch):
    monkeypatch.delenv(cl.TOKEN_ENV, raising=False)
    f = tmp_path / "fifo"
    os.mkfifo(f, 0o600)
    with pytest.raises(cl.ApiError, match="regular file"):
        cl.load_token(f)


def test_filtered_list_with_total_pages_does_not_require_total_count_match():
    def h(req):
        return httpx.Response(
            200,
            json={
                "success": True,
                "result": [{"id": "z"}],
                "result_info": {"total_pages": 1, "total_count": 7},
            },
        )

    assert len(make(h).zones("0" * 32)) == 1


def test_graphql_mutation_refused_at_send_boundary():
    c = make(lambda req: httpx.Response(200, json={"data": {}}))
    with pytest.raises(cl.ApiError, match="query"):
        c._send("POST", "/graphql", json={"query": "mutation { x }"})
