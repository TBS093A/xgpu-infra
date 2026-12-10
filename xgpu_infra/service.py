"""Application service for xgpu-infra: Site/Machine import, idempotent Core sync, and observe-only protection (INF01)."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime
from typing import Any

from xgpu_infra.domain import Machine, ManagementMode, Site
from xgpu_infra.ports import CoreInventoryPort, InventoryStore


class ObserveOnlyProtectionError(RuntimeError):
    """Raised when a destructive action is attempted on an observe-only machine (ADR A07)."""


class InfraInventoryService:
    """Owns Site/Machine definitions and syncs inventory into XGPU Core via CoreInventoryPort."""

    def __init__(self, store: InventoryStore, core: CoreInventoryPort) -> None:
        self.store = store
        self.core = core

    def register_site(self, name: str, *, location: str = "local-lab", region: str = "local", description: str = "") -> Site:
        return self.store.upsert_site(Site(name=name, location=location, region=region, description=description))

    def import_host(
        self,
        *,
        external_uid: str,
        name: str,
        site: str,
        owner_project_id: int | None = None,
        pool_id: int | None = None,
        management_mode: ManagementMode = ManagementMode.OBSERVE_ONLY,
        online: bool = True,
        address: str | None = None,
        gpu: list[dict[str, Any]] | None = None,
        cpu: dict[str, Any] | None = None,
        ram: str = "0",
        labels: dict[str, str] | None = None,
        now: datetime | None = None,
    ) -> tuple[Machine, bool]:
        """Idempotently import or refresh a local VM / bare-metal host and sync it to XGPU Core.

        - Observe-only never installs an agent and never takes resources into Terraform.
        - Offline updates ``online=False`` without destroying the machine record.
        """
        now = now or datetime.now(UTC)
        self.register_site(site)
        existing = self.store.get_machine(external_uid)
        next_rev = (existing.resource_version + 1) if existing is not None else 1

        machine = Machine(
            external_uid=external_uid,
            name=name,
            site=site,
            owner_project_id=owner_project_id if owner_project_id is not None else (existing.owner_project_id if existing else None),
            pool_id=pool_id if pool_id is not None else (existing.pool_id if existing else None),
            management_mode=management_mode,
            resource_version=next_rev,
            online=online,
            address=address if address is not None else (existing.address if existing else None),
            gpu=tuple(gpu) if gpu is not None else (existing.gpu if existing else ()),
            cpu=cpu if cpu is not None else (existing.cpu if existing else None),
            ram=ram if ram != "0" else (existing.ram if existing else "0"),
            labels=dict(labels) if labels is not None else (dict(existing.labels) if existing else {}),
            core_server_id=existing.core_server_id if existing else None,
            last_observed_at=now,
        )
        sync_res = self.core.import_host(machine)
        synced = replace(machine, core_server_id=sync_res.server_id, last_synced_at=now)
        self.store.save_machine(synced)
        return synced, sync_res.created

    def sync_site(self, site: str, *, now: datetime | None = None) -> dict[str, Any]:
        """Idempotently re-sync every machine of ``site`` into XGPU Core."""
        now = now or datetime.now(UTC)
        machines = self.store.list_machines(site=site)
        created_count = 0
        updated_count = 0
        for machine in machines:
            res = self.core.import_host(machine)
            updated = replace(machine, core_server_id=res.server_id, last_synced_at=now)
            self.store.save_machine(updated)
            if res.created:
                created_count += 1
            else:
                updated_count += 1
        return {
            "site": site,
            "total": len(machines),
            "created": created_count,
            "updated": updated_count,
        }

    def list_machines(self, *, site: str | None = None, project_id: int | None = None) -> list[dict[str, Any]]:
        return [m.to_dict() for m in self.store.list_machines(site=site, project_id=project_id)]

    def destroy_machine(self, external_uid: str) -> dict[str, Any]:
        """Destroy a managed machine; strictly refuses observe-only machines (ADR A07)."""
        machine = self.store.get_machine(external_uid)
        if machine is None:
            raise KeyError(f"Machine {external_uid!r} not found")
        if machine.management_mode == ManagementMode.OBSERVE_ONLY:
            raise ObserveOnlyProtectionError(
                f"Machine {external_uid!r} is in observe-only mode and cannot be destroyed by xgpu-infra"
            )
        self.store.delete_machine(external_uid)
        return {"destroyed": True, "external_uid": external_uid}
