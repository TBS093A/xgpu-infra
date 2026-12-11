"""Tests run the plugin without Core: opt into the insecure dev mode explicitly.

Tests that check delegation set XGPU_DELEGATION_SECRET / XGPU_ENV=production themselves, which
turns the dev mode off.
"""

import pytest


@pytest.fixture(autouse=True)
def _insecure_dev_mode(monkeypatch):
    monkeypatch.setenv("XGPU_PLUGIN_INSECURE_DEV_MODE", "true")
