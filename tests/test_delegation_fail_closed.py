"""Delegation is fail-closed: no secret means no startup, unless the dev mode is set explicitly."""

import pytest

from xgpu_infra.delegation import (
    is_delegation_secret_required,
    require_delegation_secret_on_startup,
)


def test_missing_secret_fails_startup_without_explicit_dev_mode(monkeypatch):
    monkeypatch.delenv("XGPU_PLUGIN_INSECURE_DEV_MODE", raising=False)
    monkeypatch.delenv("XGPU_DELEGATION_SECRET", raising=False)
    monkeypatch.delenv("XGPU_ENV", raising=False)
    assert is_delegation_secret_required()
    with pytest.raises(RuntimeError, match="XGPU_DELEGATION_SECRET"):
        require_delegation_secret_on_startup()


def test_dev_mode_is_ignored_in_production(monkeypatch):
    monkeypatch.setenv("XGPU_PLUGIN_INSECURE_DEV_MODE", "true")
    monkeypatch.setenv("XGPU_ENV", "production")
    monkeypatch.delenv("XGPU_DELEGATION_SECRET", raising=False)
    with pytest.raises(RuntimeError):
        require_delegation_secret_on_startup()


def test_explicit_dev_mode_allows_local_runs(monkeypatch):
    monkeypatch.delenv("XGPU_DELEGATION_SECRET", raising=False)
    monkeypatch.delenv("XGPU_ENV", raising=False)
    assert not is_delegation_secret_required()
    assert require_delegation_secret_on_startup() is None
    assert require_delegation_secret_on_startup("s3cret") == "s3cret"
