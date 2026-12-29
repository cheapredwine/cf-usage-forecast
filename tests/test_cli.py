from cf_usage_forecast import cli
from cf_usage_forecast import client as cli_client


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
    s = Stub([{"id": "a" * 32, "name": "Example Account"}, {"id": "b" * 32, "name": "X"}])
    assert cli.resolve_account(s, "Example Account") == ("a" * 32, "Example Account")


def test_resolve_account_ambiguous_or_missing_names_the_choices(monkeypatch):
    monkeypatch.delenv("CLOUDFLARE_ACCOUNT_ID", raising=False)
    s = Stub([{"id": "b" * 32, "name": "Other"}])
    try:
        cli.resolve_account(s, "Example Account")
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


def test_mixed_history_at_custom_horizon_labels_and_does_not_crash(tmp_path):
    import datetime as dt

    import pandas as pd

    from cf_usage_forecast import synth

    end = dt.date(2026, 12, 28)
    series = {  # short metric first, then a forecastable one
        "kv_operations": synth.series(20, level=1e3, annual_growth=0, end=end),
        "workers_requests": synth.series(90, level=1e5, annual_growth=0.3, end=end),
    }
    rows = []
    for k, s in series.items():
        rows += [{"metric": k, "date": d.date(), "value": v} for d, v in s.items()]
    csv = tmp_path / "usage.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    out = tmp_path / "o"
    assert cli.main(["analyze", str(csv), "--horizon", "180", "--out", str(out)]) == 0
    md = (out / "report.md").read_text()
    assert "Next 180 d" in md and "Next 365 d" not in md


def test_unknown_csv_metric_cannot_write_outside_out(tmp_path):
    import pandas as pd

    idx = pd.date_range("2026-10-01", periods=60, freq="D")
    rows = [{"metric": "../../escape", "date": d.date(), "value": 5.0} for d in idx]
    csv = tmp_path / "usage.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    out = tmp_path / "out"
    assert cli.main(["analyze", str(csv), "--out", str(out), "--horizon", "30"]) == 0
    assert not (tmp_path / "escape.png").exists()
    assert not list(tmp_path.rglob("escape*"))


def test_rerun_into_used_folder_is_refused_and_touches_nothing(tmp_path):
    # Each run owns a fresh folder; an earlier run's files (or anyone else's) are
    # never deleted or mixed with a new run.
    assert cli.main(["demo", "--out", str(tmp_path), "--horizon", "30"]) == 0
    keep = tmp_path / "charts" / "someone_elses.png"
    keep.write_bytes(b"x")
    before = sorted(p.name for p in tmp_path.rglob("*"))
    assert cli.main(["demo", "--out", str(tmp_path), "--horizon", "30"]) == 2
    assert sorted(p.name for p in tmp_path.rglob("*")) == before and keep.exists()


def test_analyze_keeps_interior_gaps_on_the_calendar(tmp_path):
    import pandas as pd

    idx = pd.date_range("2026-09-01", periods=70, freq="D")
    rows = [
        {"metric": "r2_stored_bytes", "date": d.date(), "value": 1e9 + i * 1e6}
        for i, d in enumerate(idx)
        if i != 30  # one interior day missing
    ]
    csv = tmp_path / "usage.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    out = tmp_path / "o"
    assert cli.main(["analyze", str(csv), "--horizon", "30", "--out", str(out)]) == 0
    assert "| 69 of 70 d |" in (out / "report.md").read_text()


def test_output_folder_is_claimed_atomically(tmp_path):
    import pytest

    cli.claim(tmp_path)  # the first run wins
    with pytest.raises(cli.ApiError, match="in use"):
        cli.claim(tmp_path)  # a concurrent second run loses, even past the empty check


def test_account_id_from_secrets_file(tmp_path, monkeypatch):
    import os

    f = tmp_path / "acct"
    f.write_text("c" * 32 + "\n")
    os.chmod(f, 0o600)
    monkeypatch.setattr(cli_client, "ACCOUNT_FILE", f)
    assert cli.resolve_account(Stub(fail=True), "Named") == ("c" * 32, "Named")


def test_malformed_account_id_file_is_rejected(tmp_path, monkeypatch):
    import os

    import pytest

    f = tmp_path / "acct"
    f.write_text("not-an-id\n")
    os.chmod(f, 0o600)
    monkeypatch.setattr(cli_client, "ACCOUNT_FILE", f)
    with pytest.raises(cli.ApiError, match="32 lowercase hex"):
        cli.resolve_account(Stub(fail=True), "Named")


def test_listing_denied_without_id_explains_the_fix():
    import pytest

    with pytest.raises(cli.ApiError, match="secrets/cloudflare-account-id"):
        cli.resolve_account(Stub(fail=True), "Named")


def test_no_account_configured_and_no_name_explains_the_options():
    import pytest

    with pytest.raises(cli.ApiError, match="No account selected"):
        cli.resolve_account(Stub([{"id": "a" * 32, "name": "Example Account"}]), None)
