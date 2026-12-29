from cf_usage_forecast import cli


def test_demo_writes_report_and_charts(tmp_path):
    assert cli.main(["demo", "--out", str(tmp_path), "--horizon", "60"]) == 0
    html = (tmp_path / "report.html").read_text()
    assert "SYNTHETIC DEMO" in html and "data:image/png;base64," in html
    assert (tmp_path / "charts" / "http_requests.png").stat().st_size > 10_000
    assert (tmp_path / "forecast.csv").exists()
    md = (tmp_path / "report.md").read_text()
    assert "| HTTP requests (all zones) |" in md


class Stub:
    def __init__(self, accts=None, fail=False):
        self.accts, self.fail = accts or [], fail

    def accounts(self):
        if self.fail:
            raise cli.ApiError("no permission")
        return self.accts


def test_resolve_account_by_exact_name(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    s = Stub([{"id": "a" * 32, "name": "JSherron Test Account"}, {"id": "b" * 32, "name": "X"}])
    assert cli.resolve_account(s, "JSherron Test Account") == ("a" * 32, "JSherron Test Account")


def test_resolve_account_ambiguous_or_missing_names_the_choices(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    s = Stub([{"id": "b" * 32, "name": "Other"}])
    try:
        cli.resolve_account(s, "JSherron Test Account")
    except cli.ApiError as e:
        assert "Other" in str(e) and "b" * 32 not in str(e)
    else:
        raise AssertionError("expected ApiError")


def test_resolve_account_env_id_works_when_listing_is_denied(monkeypatch):
    monkeypatch.setenv("CLOUDFLARE_ACCOUNT_ID", "c" * 32)
    assert cli.resolve_account(Stub(fail=True), "Named") == ("c" * 32, "Named")


def test_horizon_bounds_enforced(capsys):
    try:
        cli.main(["demo", "--horizon", "0"])
    except SystemExit as e:
        assert e.code == 2
    else:
        raise AssertionError("expected argparse error")
