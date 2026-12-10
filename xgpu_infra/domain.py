"""Pure domain models for xgpu-infra: Site/Location, Machine, and ManagementMode (INF01, ADR A07)."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


class ManagementMode(str, enum.Enum):
    """Graduated adoption lifecycle for local-lab and cloud machines (ADR A07)."""

    OBSERVE_ONLY = "observe-only"  # inventory & telemetry only; never installs agent or Terraform takeover
    EXECUTION = "execution"  # agent runs workloads, host lifecycle remains external
    MANAGED = "managed"  # full infra lifecycle managed by xgpu-infra


@dataclass(frozen=True)
class Site:
    name: str
    location: str = "local-lab"
    region: str = "local"
    description: str = ""
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "location": self.location,
            "region": self.region,
            "description": self.description,
            "created_at": self.created_at.isoformat(),
        }


@dataclass(frozen=True)
class Machine:
    """Infrastructure record owned by xgpu-infra and synced to XGPU Core via versioned API (ADR A05)."""

    external_uid: str
    name: str
    site: str
    owner_project_id: int | None = None
    pool_id: int | None = None
    management_mode: ManagementMode = ManagementMode.OBSERVE_ONLY
    resource_version: int = 1
    online: bool = True
    address: str | None = None
    gpu: tuple[dict[str, Any], ...] = ()
    cpu: dict[str, Any] | None = None
    ram: str = "0"
    labels: dict[str, str] = field(default_factory=dict)
    core_server_id: int | None = None
    last_observed_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    last_synced_at: datetime | None = None

    def freshness_seconds(self, now: datetime | None = None) -> float:
        ref = now or datetime.now(UTC)
        obs = self.last_observed_at
        if obs.tzinfo is None:
            obs = obs.replace(tzinfo=UTC)
        if ref.tzinfo is None:
            ref = ref.replace(tzinfo=UTC)
        return max(0.0, (ref - obs).total_seconds())

    def to_core_import_payload(self) -> dict[str, Any]:
        return {
            "external_plugin_id": "xgpu-infra",
            "external_uid": self.external_uid,
            "external_resource_version": f"rev-{self.resource_version}",
            "name": self.name,
            "site": self.site,
            "management_mode": self.management_mode.value,
            "project_id": self.owner_project_id,
            "pool_id": self.pool_id,
            "gpu": list(self.gpu),
            "cpu": self.cpu,
            "ram": self.ram,
            "labels": dict(self.labels),
            "address": self.address,
            "online": self.online,
            "observed_at": self.last_observed_at.isoformat(),
        }

    def to_dict(self, now: datetime | None = None) -> dict[str, Any]:
        return {
            "external_uid": self.external_uid,
            "name": self.name,
            "site": self.site,
            "owner_project_id": self.owner_project_id,
            "pool_id": self.pool_id,
            "management_mode": self.management_mode.value,
            "resource_version": self.resource_version,
            "online": self.online,
            "address": self.address,
            "gpu": list(self.gpu),
            "cpu": self.cpu,
            "ram": self.ram,
            "labels": dict(self.labels),
            "core_server_id": self.core_server_id,
            "last_observed_at": self.last_observed_at.isoformat(),
            "last_synced_at": self.last_synced_at.isoformat() if self.last_synced_at else None,
            "freshness_seconds": round(self.freshness_seconds(now), 2),
        }
