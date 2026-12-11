"""Tests for OBS01 versioned collector profiles (VM, bare-metal, Kubernetes)."""

from __future__ import annotations

from fastapi.testclient import TestClient

from xgpu_infra.app import create_app
from xgpu_infra.ports import FakeCoreInventoryAdapter, SqliteInventoryStore
from xgpu_infra.service import InfraInventoryService


def _client() -> TestClient:
    svc = InfraInventoryService(store=SqliteInventoryStore(":memory:"), core=FakeCoreInventoryAdapter())
    return TestClient(create_app(svc))


def test_obs01_vm_gpu_collector_profile_has_dcgm_multiline_and_bounded_buffer():
    client = _client()
    resp = client.post(
        "/operations/execute",
        json={
            "operation_id": "obs-1",
            "operation_name": "infra.render_collector_profile",
            "input": {
                "target_kind": "vm",
                "site": "local-lab",
                "otlp_gateway_endpoint": "http://gateway.local:4318",
                "project_id": 4,
                "has_nvidia_gpu": True,
                "buffer_max_mb": 128,
            },
        },
    )
    assert resp.status_code == 200, resp.text
    profile = resp.json()["output"]
    assert profile["profile_version"] == "1.0.0"
    assert profile["metric_capabilities"]["gpu"] == "supported"
    assert profile["deployment"]["kind"] == "systemd-unit"

    otel = profile["otel_config"]
    assert "prometheus/dcgm" in otel["receivers"]
    assert "journald/host" in otel["receivers"]
    # Multiline traceback operator present
    ops = otel["receivers"]["journald/host"]["operators"]
    assert any(o["type"] == "recombine" and "Traceback" in o["is_first_entry"] for o in ops)
    # Bounded disk buffer, JSON OTLP encoding & retry policy present
    exp = otel["exporters"]["otlphttp/gateway"]
    assert exp["encoding"] == "json"
    assert exp["sending_queue"]["storage"] == "file_storage/buffer"
    assert exp["retry_on_failure"]["enabled"] is True
    assert profile["buffer_policy"]["delivery_semantics"] == "at_least_once_bounded_drop_on_overflow"


def test_obs01_cpu_only_k8s_profile_marks_gpu_unsupported_and_uses_daemonset():
    client = _client()
    resp = client.post(
        "/capabilities/infra.collector.profile",
        json={
            "target_kind": "kubernetes",
            "site": "k8s-lab",
            "otlp_gateway_endpoint": "http://gateway.k8s:4318",
            "has_nvidia_gpu": False,
        },
    )
    assert resp.status_code == 200, resp.text
    profile = resp.json()
    assert profile["metric_capabilities"]["gpu"] == "unsupported"
    assert "prometheus/dcgm" not in profile["otel_config"]["receivers"]
    assert "filelog/containers" in profile["otel_config"]["receivers"]
    assert profile["deployment"]["kind"] == "DaemonSet"
    # No duplicate receivers
    m_rec = profile["otel_config"]["service"]["pipelines"]["metrics"]["receivers"]
    assert len(m_rec) == len(set(m_rec))
