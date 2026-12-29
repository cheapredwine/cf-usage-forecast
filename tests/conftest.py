import pytest

from cf_usage_forecast import client


@pytest.fixture(autouse=True)
def no_real_secrets(tmp_path, monkeypatch):
    """Tests never read the real token or account ID in secrets/."""
    monkeypatch.setattr(client, "TOKEN_FILE", tmp_path / "no-token")
    monkeypatch.setattr(client, "ACCOUNT_FILE", tmp_path / "no-account-id")
    monkeypatch.delenv(client.TOKEN_ENV, raising=False)
    monkeypatch.delenv(client.ACCOUNT_ENV, raising=False)
