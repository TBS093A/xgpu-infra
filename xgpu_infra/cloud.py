"""ComputeProvider Port, Single-Provider Adapter, Idempotent Provisioning & Orphan Reconciliation (Stage E4: C01).

Design invariants (per C01):
- Clean Architecture ``ComputeProviderPort`` with a single concrete provider adapter first (never
  parallel multi-cloud sprawl before the first end-to-end lifecycle works).
- ``CloudAccount`` references a ``SecretRef`` (never embeds raw cloud API keys).
- ``provision_instance`` is strictly idempotent by ``idempotency_key``.
- If provisioning/bootstrap is interrupted mid-flight, ``reconcile_orphans`` detects and terminates
  unregistered paid VMs against real provider state so zero paid VMs leak.
"""

from __future__ import annotations

import enum
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Protocol

from xgpu_infra.ansible import AnsibleRunnerPort, BootstrapHostTarget, BootstrapRequest


class InstanceState(str, enum.Enum):
    CREATING = "CREATING"
    RUNNING = "RUNNING"
    STOPPED = "STOPPED"
    DELETED = "DELETED"


@dataclass(frozen=True)
class CloudAccount:
    account_id: str
    provider: str  # e.g. "hetzner-gpu" | "runpod-lab"
    project_id: int
    region: str
    credential_secret_ref: str  # SecretRef name only; never plaintext


@dataclass(frozen=True)
class ComputeSku:
    sku_id: str
    provider: str
    gpu_model: str
    gpu_count: int
    vram_mb: int
    cpu_cores: int
    ram_mb: int
    hourly_price_usd: float


@dataclass
class ProviderInstance:
    instance_id: str
    idempotency_key: str
    account_id: str
    sku_id: str
    project_id: int
    site: str
    address: str
    state: InstanceState = InstanceState.RUNNING
    registered_in_xgpu: bool = False
    created_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "instance_id": self.instance_id,
            "idempotency_key": self.idempotency_key,
            "account_id": self.account_id,
            "sku_id": self.sku_id,
            "project_id": self.project_id,
            "site": self.site,
            "address": self.address,
            "state": self.state.value,
            "registered_in_xgpu": self.registered_in_xgpu,
            "created_at": self.created_at.isoformat(),
        }


class ComputeProviderPort(Protocol):
    """Port for cloud GPU instance lifecycle management (C01)."""

    def list_skus(self) -> list[ComputeSku]: ...
    def create_instance(
        self,
        *,
        account: CloudAccount,
        sku_id: str,
        site: str,
        idempotency_key: str,
    ) -> tuple[ProviderInstance, bool]: ...
    def start_instance(self, instance_id: str) -> ProviderInstance: ...
    def stop_instance(self, instance_id: str) -> ProviderInstance: ...
    def delete_instance(self, instance_id: str) -> ProviderInstance: ...
    def list_live_instances(self, *, account_id: str | None = None) -> list[ProviderInstance]: ...


class SingleCloudProviderAdapter:
    """First concrete ComputeProvider adapter implementing idempotent create/start/stop/delete (C01)."""

    def __init__(self, provider_name: str = "hetzner-gpu") -> None:
        self.provider_name = provider_name
        self._skus: dict[str, ComputeSku] = {
            "gpu-rtx4090-1x": ComputeSku(
                sku_id="gpu-rtx4090-1x",
                provider=provider_name,
                gpu_model="RTX 4090",
                gpu_count=1,
                vram_mb=24576,
                cpu_cores=16,
                ram_mb=65536,
                hourly_price_usd=0.65,
            ),
            "gpu-l4-1x": ComputeSku(
                sku_id="gpu-l4-1x",
                provider=provider_name,
                gpu_model="NVIDIA L4",
                gpu_count=1,
                vram_mb=24576,
                cpu_cores=8,
                ram_mb=32768,
                hourly_price_usd=0.45,
            ),
        }
        self._instances: dict[str, ProviderInstance] = {}
        self._by_idempotency: dict[tuple[str, str], str] = {}

    def list_skus(self) -> list[ComputeSku]:
        return list(self._skus.values())

    def create_instance(
        self,
        *,
        account: CloudAccount,
        sku_id: str,
        site: str,
        idempotency_key: str,
    ) -> tuple[ProviderInstance, bool]:
        if sku_id not in self._skus:
            raise ValueError(f"Unknown SKU {sku_id!r} for provider {self.provider_name!r}")
        key = (account.account_id, idempotency_key)
        if key in self._by_idempotency:
            existing = self._instances[self._by_idempotency[key]]
            if existing.state != InstanceState.DELETED:
                return existing, False

        inst_id = f"{self.provider_name}-{uuid.uuid4().hex[:10]}"
        inst = ProviderInstance(
            instance_id=inst_id,
            idempotency_key=idempotency_key,
            account_id=account.account_id,
            sku_id=sku_id,
            project_id=account.project_id,
            site=site,
            address=f"10.200.0.{len(self._instances) + 10}",
            state=InstanceState.RUNNING,
        )
        self._instances[inst_id] = inst
        self._by_idempotency[key] = inst_id
        return inst, True

    def start_instance(self, instance_id: str) -> ProviderInstance:
        inst = self._require(instance_id)
        if inst.state == InstanceState.DELETED:
            raise RuntimeError(f"Cannot start deleted instance {instance_id!r}")
        inst.state = InstanceState.RUNNING
        return inst

    def stop_instance(self, instance_id: str) -> ProviderInstance:
        inst = self._require(instance_id)
        if inst.state == InstanceState.DELETED:
            raise RuntimeError(f"Cannot stop deleted instance {instance_id!r}")
        inst.state = InstanceState.STOPPED
        return inst

    def delete_instance(self, instance_id: str) -> ProviderInstance:
        inst = self._require(instance_id)
        inst.state = InstanceState.DELETED
        return inst

    def list_live_instances(self, *, account_id: str | None = None) -> list[ProviderInstance]:
        return [
            inst
            for inst in self._instances.values()
            if inst.state != InstanceState.DELETED and (account_id is None or inst.account_id == account_id)
        ]

    def _require(self, instance_id: str) -> ProviderInstance:
        inst = self._instances.get(instance_id)
        if inst is None:
            raise KeyError(f"Unknown instance {instance_id!r}")
        return inst


class CloudLifecycleService:
    """Coordinates idempotent VM provisioning, Ansible agent bootstrap, and orphan VM cleanup (C01)."""

    def __init__(self, provider: ComputeProviderPort, bootstrapper: AnsibleRunnerPort) -> None:
        self.provider = provider
        self.bootstrapper = bootstrapper
        self._accounts: dict[str, CloudAccount] = {}

    def register_account(self, account: CloudAccount) -> CloudAccount:
        self._accounts[account.account_id] = account
        return account

    def provision_and_bootstrap(
        self,
        *,
        account_id: str,
        sku_id: str,
        site: str,
        idempotency_key: str,
        otlp_gateway_endpoint: str,
        ssh_key_secret: str,
        agent_token_secret: str,
        simulate_bootstrap_interrupt: bool = False,
    ) -> dict[str, Any]:
        """Idempotently provision a GPU VM, bootstrap xgpu-agent + collector, and register with Core (C01)."""
        account = self._accounts.get(account_id)
        if account is None:
            raise KeyError(f"Unknown CloudAccount {account_id!r}")
        inst, created = self.provider.create_instance(
            account=account,
            sku_id=sku_id,
            site=site,
            idempotency_key=idempotency_key,
        )
        if simulate_bootstrap_interrupt:
            raise RuntimeError(f"Simulated crash after creating paid VM {inst.instance_id} (before registration)")

        if not inst.registered_in_xgpu:
            boot_results = self.bootstrapper.run_bootstrap(
                BootstrapRequest(
                    playbook_version="1.0.0",
                    targets=(
                        BootstrapHostTarget(
                            external_uid=inst.instance_id,
                            name=inst.instance_id,
                            address=inst.address,
                            site=site,
                            project_id=account.project_id,
                            has_nvidia_gpu=True,
                        ),
                    ),
                    otlp_gateway_endpoint=otlp_gateway_endpoint,
                    ssh_key_secret=ssh_key_secret,
                    agent_token_secret=agent_token_secret,
                )
            )
            if boot_results[0].status != "SUCCEEDED":
                # Clean up immediately so a failed bootstrap never leaks a paid VM
                self.provider.delete_instance(inst.instance_id)
                raise RuntimeError(f"Bootstrap failed on {inst.instance_id}: {boot_results[0].failed_step}")
            inst.registered_in_xgpu = True

        return {"created": created, "instance": inst.to_dict()}

    def reconcile_orphans(self, *, account_id: str | None = None) -> dict[str, Any]:
        """Compare real provider VMs against registered XGPU nodes and terminate unregistered orphan VMs (C01)."""
        live = self.provider.list_live_instances(account_id=account_id)
        terminated: list[str] = []
        kept: list[str] = []
        for inst in live:
            if not inst.registered_in_xgpu:
                self.provider.delete_instance(inst.instance_id)
                terminated.append(inst.instance_id)
            else:
                kept.append(inst.instance_id)
        return {"terminated_orphans": terminated, "healthy_instances": kept}
