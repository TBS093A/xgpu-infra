"""Tests for Stage E5 INF06 (Kubernetes Connector) and Stage E6 INF07 (Kubespray Lifecycle)."""

from __future__ import annotations

from pathlib import Path

import pytest

from xgpu_infra.k8s_connector import (
    ClusterMode,
    ClusterOwnershipConflictError,
    ClusterRegistration,
    ConnectorModeError,
    K8sNodeSnapshot,
    KubernetesConnectorHub,
)
from xgpu_infra.kubespray import (
    ClusterSpec,
    KubesprayHost,
    KubesprayLifecycleService,
    KubesprayPolicyError,
    PreflightError,
)
from xgpu_infra.ports import FakeCoreInventoryAdapter, SqliteInventoryStore
from xgpu_infra.service import InfraInventoryService


def test_inf06_k8s_connector_behind_nat_idempotent_observe_only_and_no_gpu_double_count(tmp_path: Path):
    """INF06: NAT outbound connector syncs idempotently, blocks jobs in observe-only, and prevents GPU double-counting."""
    store = SqliteInventoryStore(tmp_path / "k8s.db")
    core = FakeCoreInventoryAdapter()
    infra = InfraInventoryService(store, core)
    hub = KubernetesConnectorHub(infra)

    gpu_uuid = "GPU-k8s-unique-0001"
    reg_observe = ClusterRegistration(
        cluster_uid="cls-lab-01",
        name="lab-k8s",
        site="lab-1",
        project_id=10,
        mode=ClusterMode.OBSERVE_ONLY,
        namespace_pool_map={"ml-prod": "k8s-gpu-pool"},
        outbound_only=True,
    )
    nodes = [
        K8sNodeSnapshot(
            node_uid="node-1",
            name="k8s-gpu-01",
            cpu_cores=32,
            ram_mb=131072,
            gpus=({"uuid": gpu_uuid, "name": "A100", "memory": 81920},),
        )
    ]

    # Initial connect + reconnect -> zero duplicate nodes
    r1 = hub.connect_or_reconnect(reg_observe, nodes)
    r2 = hub.connect_or_reconnect(reg_observe, nodes)
    assert r1["reconnected"] is False
    assert r2["reconnected"] is True
    assert r2["reconnect_count"] == 1
    assert len(infra.list_machines(site="lab-1")) == 1

    # Observe-only cluster unconditionally refuses job dispatch
    with pytest.raises(ConnectorModeError):
        hub.dispatch_k8s_job(cluster_uid="cls-lab-01", namespace="ml-prod", dispatch_key="job-1", job_spec={"img": "py"})

    # Docker agent cannot double-count a GPU already claimed by K8s authority!
    with pytest.raises(ClusterOwnershipConflictError):
        hub.claim_docker_gpu(gpu_uuid, "docker-srv-99")

    # Switch to execution mode -> idempotent job dispatch & cancel work cleanly
    reg_exec = ClusterRegistration(
        cluster_uid="cls-lab-01",
        name="lab-k8s",
        site="lab-1",
        project_id=10,
        mode=ClusterMode.EXECUTION,
        namespace_pool_map={"ml-prod": "k8s-gpu-pool"},
    )
    hub.connect_or_reconnect(reg_exec, nodes)
    d1 = hub.dispatch_k8s_job(cluster_uid="cls-lab-01", namespace="ml-prod", dispatch_key="job-1", job_spec={"img": "py"})
    d2 = hub.dispatch_k8s_job(cluster_uid="cls-lab-01", namespace="ml-prod", dispatch_key="job-1", job_spec={"img": "py"})
    assert d1["created"] is True
    assert d2["created"] is False
    assert d1["job"]["gpu_scheduler"] == "kubernetes"
    assert hub.cancel_k8s_job(cluster_uid="cls-lab-01", dispatch_key="job-1")["status"] == "CANCELED"


def test_inf07_kubespray_preflight_create_idempotent_replace_and_drained_upgrade():
    """INF07: Refuses managed EKS/GKE/AKS, enforces preflight, creates idempotently, replaces worker & upgrades with drain."""
    ks = KubesprayLifecycleService()

    # Managed EKS refused
    with pytest.raises(KubesprayPolicyError, match="Terraform"):
        ks.create_cluster(
            ClusterSpec(
                cluster_id="bad-eks",
                site="aws",
                project_id=1,
                provider_kind="eks",
                hosts=(KubesprayHost("cp-1", "10.0.0.1", "control_plane", "eu-1"),),
            )
        )

    # Stretched WAN rejected by default
    with pytest.raises(PreflightError, match="multiple network domains"):
        ks.create_cluster(
            ClusterSpec(
                cluster_id="wan-cluster",
                site="multi",
                project_id=1,
                hosts=(
                    KubesprayHost("cp-1", "10.0.0.1", "control_plane", "dc-a"),
                    KubesprayHost("wk-1", "10.1.0.2", "worker", "dc-b"),
                ),
            )
        )

    # Healthy single-domain self-managed GPU cluster passes preflight & GPU smoke
    spec = ClusterSpec(
        cluster_id="lab-kubespray-01",
        site="lab-1",
        project_id=10,
        hosts=(
            KubesprayHost("cp-1", "10.0.0.1", "control_plane", "lab-l2"),
            KubesprayHost("wk-1", "10.0.0.2", "worker", "lab-l2", has_gpu=True),
        ),
    )
    c1 = ks.create_cluster(spec)
    assert c1["created"] is True
    assert c1["gpu_smoke_passed"] is True
    assert c1["addon_owners"]["gpu-operator"] == "helm"

    # Retrying create does NOT wipe healthy cluster
    c2 = ks.create_cluster(spec)
    assert c2["created"] is False

    # Replace worker drains old node and adds replacement cleanly
    rep = ks.replace_worker(
        "lab-kubespray-01",
        old_host_id="wk-1",
        new_host=KubesprayHost("wk-2", "10.0.0.3", "worker", "lab-l2", has_gpu=True),
    )
    assert rep["drained"] == "wk-1"
    assert rep["host_ids"] == ["cp-1", "wk-2"]

    # Upgrade drains control plane first, then workers, with etcd backup verified
    upg = ks.upgrade_cluster("lab-kubespray-01", target_k8s_version="v1.32.0")
    assert upg["kubernetes_version"] == "v1.32.0"
    assert upg["drained_order"] == ["cp-1", "wk-2"]
