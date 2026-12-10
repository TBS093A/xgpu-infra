"""Outbound NAT-friendly Kubernetes Cluster Connector & Inventory Sync (Stage E5: INF06).

Design invariants:
- Outbound-only connection from inside the cluster (works cleanly behind NAT without exposing a
  public Kubernetes API endpoint).
- Scoped least-privilege RBAC (namespace-bounded; never requires cluster-admin for workload execution).
- ``observe-only`` and ``execution`` are strictly separate modes: ``observe-only`` syncs cluster
  and GPU inventory but unconditionally refuses job dispatch.
- Consistent 1:1 node identity (``k8s:<cluster_uid>:<node_uid>``): reconnects NEVER create duplicate
  nodes, and each physical GPU device UUID is owned by a single scheduler authority (never double-counted).
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any

from xgpu_infra.domain import ManagementMode
from xgpu_infra.service import InfraInventoryService


class ConnectorModeError(PermissionError):
    """Raised when workload dispatch is attempted on an observe-only Kubernetes cluster."""


class ClusterOwnershipConflictError(RuntimeError):
    """Raised when a GPU UUID is already claimed by another scheduling authority (prevents double counting)."""


class ClusterMode(str, enum.Enum):
    OBSERVE_ONLY = "observe-only"
    EXECUTION = "execution"


@dataclass(frozen=True)
class K8sNodeSnapshot:
    node_uid: str
    name: str
    cpu_cores: float
    ram_mb: int
    gpus: tuple[dict[str, Any], ...] = ()  # each dict has {"uuid", "name", "memory"}
    ready: bool = True
    labels: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class ClusterRegistration:
    cluster_uid: str
    name: str
    site: str
    project_id: int
    mode: ClusterMode = ClusterMode.OBSERVE_ONLY
    namespace_pool_map: dict[str, str] = field(default_factory=dict)  # k8s namespace -> xgpu pool name
    outbound_only: bool = True
    rbac_scope: str = "namespace-scoped"  # never cluster-admin for workload execution


@dataclass
class ConnectedCluster:
    registration: ClusterRegistration
    nodes: dict[str, K8sNodeSnapshot] = field(default_factory=dict)  # node_uid -> snapshot
    connected_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_heartbeat_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    reconnect_count: int = 0
    dispatched_jobs: dict[str, dict[str, Any]] = field(default_factory=dict)  # dispatch_key -> k8s job record


class KubernetesConnectorHub:
    """Manages outbound cluster connectors, idempotent node sync, and single-authority GPU tracking (INF06)."""

    def __init__(self, infra: InfraInventoryService) -> None:
        self._infra = infra
        self._clusters: dict[str, ConnectedCluster] = {}
        self._gpu_authority: dict[str, str] = {}  # device_uuid -> "k8s:<cluster_uid>" | "docker:<server_uid>"

    def claim_docker_gpu(self, device_uuid: str, server_uid: str) -> None:
        """Record a GPU owned by a Docker agent so a K8s connector cannot double-count it."""
        existing = self._gpu_authority.get(device_uuid)
        owner = f"docker:{server_uid}"
        if existing is not None and existing != owner:
            raise ClusterOwnershipConflictError(
                f"GPU {device_uuid!r} is already owned by {existing!r}; refusing duplicate claim by {owner!r}"
            )
        self._gpu_authority[device_uuid] = owner

    def connect_or_reconnect(
        self,
        registration: ClusterRegistration,
        nodes: list[K8sNodeSnapshot],
        *,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        """Idempotently register or reconnect a cluster behind NAT and sync its nodes without duplication."""
        now = now or datetime.now(UTC)
        if registration.rbac_scope.lower() == "cluster-admin" and registration.mode == ClusterMode.EXECUTION:
            raise PermissionError("Execution connector must use namespace-scoped RBAC, not cluster-admin")

        authority = f"k8s:{registration.cluster_uid}"
        # Verify no GPU UUID is double-counted across another authority
        for node in nodes:
            for gpu in node.gpus:
                uuid_str = str(gpu.get("uuid") or "")
                if not uuid_str:
                    continue
                owner = self._gpu_authority.get(uuid_str)
                if owner is not None and owner != authority:
                    raise ClusterOwnershipConflictError(
                        f"GPU {uuid_str!r} on K8s node {node.name!r} is already managed by {owner!r} (no double-counting)"
                    )

        existing = self._clusters.get(registration.cluster_uid)
        reconnected = existing is not None
        if existing is None:
            cluster = ConnectedCluster(registration=registration, connected_at=now, last_heartbeat_at=now)
            self._clusters[registration.cluster_uid] = cluster
        else:
            cluster = existing
            cluster.registration = registration
            cluster.last_heartbeat_at = now
            cluster.reconnect_count += 1

        mgmt_mode = (
            ManagementMode.OBSERVE_ONLY
            if registration.mode == ClusterMode.OBSERVE_ONLY
            else ManagementMode.EXECUTION
        )
        synced_nodes: list[str] = []
        cluster.nodes.clear()
        for node in nodes:
            cluster.nodes[node.node_uid] = node
            for gpu in node.gpus:
                uuid_str = str(gpu.get("uuid") or "")
                if uuid_str:
                    self._gpu_authority[uuid_str] = authority
            external_uid = f"k8s:{registration.cluster_uid}:{node.node_uid}"
            self._infra.import_host(
                external_uid=external_uid,
                name=node.name,
                site=registration.site,
                owner_project_id=registration.project_id,
                management_mode=mgmt_mode,
                online=node.ready,
                gpu=list(node.gpus),
                cpu={"cores": node.cpu_cores},
                ram=f"{node.ram_mb}MB",
            )
            synced_nodes.append(external_uid)

        return {
            "cluster_uid": registration.cluster_uid,
            "reconnected": reconnected,
            "reconnect_count": cluster.reconnect_count,
            "mode": registration.mode.value,
            "outbound_only": registration.outbound_only,
            "synced_nodes": synced_nodes,
        }

    def dispatch_k8s_job(
        self,
        *,
        cluster_uid: str,
        namespace: str,
        dispatch_key: str,
        job_spec: dict[str, Any],
    ) -> dict[str, Any]:
        """Idempotently dispatch a K8s Job through the connector (refused in observe-only mode, INF06 + Z01)."""
        cluster = self._clusters.get(cluster_uid)
        if cluster is None:
            raise KeyError(f"Unknown Kubernetes cluster {cluster_uid!r}")
        if cluster.registration.mode == ClusterMode.OBSERVE_ONLY:
            raise ConnectorModeError(
                f"Cluster {cluster_uid!r} is in observe-only mode; job dispatch is forbidden"
            )
        if cluster.registration.namespace_pool_map and namespace not in cluster.registration.namespace_pool_map:
            raise PermissionError(f"Namespace {namespace!r} is not mapped for cluster {cluster_uid!r}")

        if dispatch_key in cluster.dispatched_jobs:
            return {"created": False, "job": cluster.dispatched_jobs[dispatch_key]}

        record = {
            "dispatch_key": dispatch_key,
            "cluster_uid": cluster_uid,
            "namespace": namespace,
            "pool": cluster.registration.namespace_pool_map.get(namespace),
            "status": "RUNNING",
            "gpu_scheduler": "kubernetes",  # GPU allocation strictly delegated to K8s
            "spec": dict(job_spec),
        }
        cluster.dispatched_jobs[dispatch_key] = record
        return {"created": True, "job": record}

    def cancel_k8s_job(self, *, cluster_uid: str, dispatch_key: str) -> dict[str, Any]:
        cluster = self._clusters.get(cluster_uid)
        if cluster is None or dispatch_key not in cluster.dispatched_jobs:
            raise KeyError(f"Dispatched K8s job {dispatch_key!r} not found on cluster {cluster_uid!r}")
        cluster.dispatched_jobs[dispatch_key]["status"] = "CANCELED"
        return cluster.dispatched_jobs[dispatch_key]
