"""Tests for xgpu-infra plugin service (INF01, ADR A01/A05/A07)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from xgpu_infra.app import create_app, load_manifest
from xgpu_infra.ports import FakeCoreInventoryAdapter, SqliteInventoryStore
from xgpu_infra.service import InfraInventoryService


def _client() -> tuple[TestClient, FakeCoreInventoryAdapter]:
    store = SqliteInventoryStore(":memory:")
    core = FakeCoreInventoryAdapter()
    svc = InfraInventoryService(store=store, core=core)
    return TestClient(create_app(svc)), core


def test_health_and_manifest_contract():
    client, _ = _client()
    assert client.get("/health").json() == {"status": "ok", "plugin_id": "xgpu-infra", "version": "1.1.0"}
    manifest = client.get("/manifest").json()
    assert manifest["id"] == "xgpu-infra"
    assert manifest["tool_namespace"] == "infra"
    assert manifest["core_api_range"] == ">=2.1.0,<3.0.0"
    assert load_manifest()["operations"]


def test_inf01_local_host_import_idempotent_observe_only_and_offline_safe():
    client, core = _client()

    # Import existing local VM in observe-only mode
    r1 = client.post(
        "/operations/execute",
        json={
            "operation_id": "op-1",
            "operation_name": "infra.import_host",
            "input": {
                "external_uid": "lab-host-01",
                "name": "workstation-rtx4090",
                "site": "local-lab",
                "project_id": 7,
                "management_mode": "observe-only",
                "gpu": [{"name": "RTX 4090", "memory": 24576, "uuid": "GPU-LOCAL-01"}],
                "online": True,
            },
        },
    )
    assert r1.status_code == 200, r1.text
    out1 = r1.json()["output"]
    assert out1["created"] is True
    assert out1["machine"]["owner_project_id"] == 7
    assert out1["machine"]["management_mode"] == "observe-only"
    assert out1["machine"]["core_server_id"] == 1
    assert out1["machine"]["freshness_seconds"] >= 0.0

    # Second import / sync is strictly idempotent (same core_server_id, created=False)
    r2 = client.post(
        "/operations/execute",
        json={
            "operation_id": "op-2",
            "operation_name": "infra.sync_inventory",
            "input": {"site": "local-lab"},
        },
    )
    assert r2.status_code == 200
    assert r2.json()["output"] == {"site": "local-lab", "total": 1, "created": 0, "updated": 1}

    # Marking offline updates status without destroying the machine
    r3 = client.post(
        "/operations/execute",
        json={
            "operation_id": "op-3",
            "operation_name": "infra.import_host",
            "input": {
                "external_uid": "lab-host-01",
                "name": "workstation-rtx4090",
                "site": "local-lab",
                "management_mode": "observe-only",
                "online": False,
            },
        },
    )
    assert r3.status_code == 200 and r3.json()["output"]["created"] is False
    listed = client.post(
        "/operations/execute",
        json={"operation_id": "op-4", "operation_name": "infra.list_machines", "input": {"site": "local-lab"}},
    ).json()["output"]["items"]
    assert len(listed) == 1 and listed[0]["online"] is False

    # observe-only machine is strictly protected from destroy (409 Conflict)
    blocked = client.post(
        "/operations/execute",
        json={
            "operation_id": "op-5",
            "operation_name": "infra.destroy_machine",
            "input": {"external_uid": "lab-host-01"},
        },
    )
    assert blocked.status_code == 409 and "observe-only" in blocked.text
    assert len(core.calls) == 3


def test_capability_inventory_read_and_managed_destroy():
    client, _ = _client()
    client.post(
        "/capabilities/infra.host.import",
        json={
            "external_uid": "managed-vm-1",
            "name": "ephemeral-gpu-vm",
            "site": "cloud-lab",
            "project_id": 2,
            "management_mode": "managed",
        },
    )
    inv = client.post("/capabilities/infra.inventory.read", json={"site": "cloud-lab"})
    assert inv.status_code == 200
    assert len(inv.json()["machines"]) == 1 and len(inv.json()["sites"]) == 1

    destroyed = client.post("/capabilities/infra.machine.destroy", json={"external_uid": "managed-vm-1"})
    assert destroyed.status_code == 200 and destroyed.json()["destroyed"] is True
