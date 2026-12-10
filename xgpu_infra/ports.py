"""Ports and Adapters for xgpu-infra (Core API sync & durable local-lab store, ADR A05)."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, Protocol

import httpx

from xgpu_infra.domain import Machine, ManagementMode, Site


@dataclass(frozen=True)
class CoreImportResult:
    created: bool
    server_id: int
    management_mode: str
    agent_token_issued: bool = False


class CoreInventoryPort(Protocol):
    """Versioned Core API boundary — xgpu-infra NEVER writes directly to Core PG tables (ADR A05)."""

    def import_host(self, machine: Machine) -> CoreImportResult: ...


class HttpCoreInventoryAdapter:
    """Calls XGPU Core ``POST /compute/v1/import-host`` using a scoped service-account token."""

    def __init__(self, core_base_url: str, bearer_token: str, timeout_seconds: float = 10.0) -> None:
        self.core_base_url = core_base_url.rstrip("/")
        self.bearer_token = bearer_token
        self.timeout_seconds = timeout_seconds

    def import_host(self, machine: Machine) -> CoreImportResult:
        resp = httpx.post(
            f"{self.core_base_url}/compute/v1/import-host",
            json=machine.to_core_import_payload(),
            headers={"Authorization": f"Bearer {self.bearer_token}"},
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        body = resp.json()
        return CoreImportResult(
            created=bool(body["created"]),
            server_id=int(body["server"]["id"]),
            management_mode=str(body["server"]["management_mode"]),
            agent_token_issued=body.get("agent_token") is not None,
        )


class FakeCoreInventoryAdapter:
    """Deterministic in-memory Core API stub for unit/contract testing."""

    def __init__(self) -> None:
        self._by_uid: dict[str, dict[str, Any]] = {}
        self._next_id = 1
        self.calls: list[dict[str, Any]] = []

    def import_host(self, machine: Machine) -> CoreImportResult:
        payload = machine.to_core_import_payload()
        self.calls.append(payload)
        existing = self._by_uid.get(machine.external_uid)
        if existing is None:
            sid = self._next_id
            self._next_id += 1
            self._by_uid[machine.external_uid] = {"id": sid, **payload}
            return CoreImportResult(
                created=True,
                server_id=sid,
                management_mode=machine.management_mode.value,
                agent_token_issued=machine.management_mode != ManagementMode.OBSERVE_ONLY,
            )
        sid = existing["id"]
        self._by_uid[machine.external_uid] = {"id": sid, **payload}
        return CoreImportResult(
            created=False,
            server_id=sid,
            management_mode=machine.management_mode.value,
            agent_token_issued=False,
        )


class InventoryStore(Protocol):
    def upsert_site(self, site: Site) -> Site: ...
    def list_sites(self) -> list[Site]: ...
    def get_machine(self, external_uid: str) -> Machine | None: ...
    def save_machine(self, machine: Machine) -> Machine: ...
    def delete_machine(self, external_uid: str) -> bool: ...
    def list_machines(self, *, site: str | None = None, project_id: int | None = None) -> list[Machine]: ...


class SqliteInventoryStore:
    """Zero-dependency durable plugin store (SQLite by default for local-lab)."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS sites (
                name TEXT PRIMARY KEY,
                location TEXT NOT NULL,
                region TEXT NOT NULL,
                description TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS machines (
                external_uid TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                site TEXT NOT NULL,
                owner_project_id INTEGER,
                pool_id INTEGER,
                management_mode TEXT NOT NULL,
                resource_version INTEGER NOT NULL,
                online INTEGER NOT NULL,
                address TEXT,
                gpu_json TEXT NOT NULL,
                cpu_json TEXT,
                ram TEXT NOT NULL,
                labels_json TEXT NOT NULL,
                core_server_id INTEGER,
                last_observed_at TEXT NOT NULL,
                last_synced_at TEXT
            )
            """
        )
        self._conn.commit()

    def upsert_site(self, site: Site) -> Site:
        self._conn.execute(
            """
            INSERT INTO sites (name, location, region, description, created_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(name) DO UPDATE SET
                location = excluded.location,
                region = excluded.region,
                description = excluded.description
            """,
            (site.name, site.location, site.region, site.description, site.created_at.isoformat()),
        )
        self._conn.commit()
        return site

    def list_sites(self) -> list[Site]:
        rows = self._conn.execute(
            "SELECT name, location, region, description, created_at FROM sites ORDER BY name"
        ).fetchall()
        return [
            Site(
                name=r[0],
                location=r[1],
                region=r[2],
                description=r[3],
                created_at=datetime.fromisoformat(r[4]),
            )
            for r in rows
        ]

    @staticmethod
    def _row_to_machine(r: tuple[Any, ...]) -> Machine:
        return Machine(
            external_uid=r[0],
            name=r[1],
            site=r[2],
            owner_project_id=r[3],
            pool_id=r[4],
            management_mode=ManagementMode(r[5]),
            resource_version=int(r[6]),
            online=bool(r[7]),
            address=r[8],
            gpu=tuple(json.loads(r[9])),
            cpu=json.loads(r[10]) if r[10] else None,
            ram=r[11],
            labels=json.loads(r[12]),
            core_server_id=r[13],
            last_observed_at=datetime.fromisoformat(r[14]),
            last_synced_at=datetime.fromisoformat(r[15]) if r[15] else None,
        )

    def get_machine(self, external_uid: str) -> Machine | None:
        row = self._conn.execute(
            """
            SELECT external_uid, name, site, owner_project_id, pool_id, management_mode,
                   resource_version, online, address, gpu_json, cpu_json, ram, labels_json,
                   core_server_id, last_observed_at, last_synced_at
            FROM machines WHERE external_uid = ?
            """,
            (external_uid,),
        ).fetchone()
        return self._row_to_machine(row) if row else None

    def save_machine(self, machine: Machine) -> Machine:
        self._conn.execute(
            """
            INSERT INTO machines (
                external_uid, name, site, owner_project_id, pool_id, management_mode,
                resource_version, online, address, gpu_json, cpu_json, ram, labels_json,
                core_server_id, last_observed_at, last_synced_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(external_uid) DO UPDATE SET
                name = excluded.name,
                site = excluded.site,
                owner_project_id = excluded.owner_project_id,
                pool_id = excluded.pool_id,
                management_mode = excluded.management_mode,
                resource_version = excluded.resource_version,
                online = excluded.online,
                address = excluded.address,
                gpu_json = excluded.gpu_json,
                cpu_json = excluded.cpu_json,
                ram = excluded.ram,
                labels_json = excluded.labels_json,
                core_server_id = excluded.core_server_id,
                last_observed_at = excluded.last_observed_at,
                last_synced_at = excluded.last_synced_at
            """,
            (
                machine.external_uid,
                machine.name,
                machine.site,
                machine.owner_project_id,
                machine.pool_id,
                machine.management_mode.value,
                machine.resource_version,
                1 if machine.online else 0,
                machine.address,
                json.dumps(list(machine.gpu)),
                json.dumps(machine.cpu) if machine.cpu is not None else None,
                machine.ram,
                json.dumps(machine.labels),
                machine.core_server_id,
                machine.last_observed_at.isoformat(),
                machine.last_synced_at.isoformat() if machine.last_synced_at else None,
            ),
        )
        self._conn.commit()
        return replace(machine)

    def delete_machine(self, external_uid: str) -> bool:
        cur = self._conn.execute("DELETE FROM machines WHERE external_uid = ?", (external_uid,))
        self._conn.commit()
        return cur.rowcount > 0

    def list_machines(self, *, site: str | None = None, project_id: int | None = None) -> list[Machine]:
        clauses: list[str] = []
        params: list[Any] = []
        if site is not None:
            clauses.append("site = ?")
            params.append(site)
        if project_id is not None:
            clauses.append("owner_project_id = ?")
            params.append(project_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"""
            SELECT external_uid, name, site, owner_project_id, pool_id, management_mode,
                   resource_version, online, address, gpu_json, cpu_json, ram, labels_json,
                   core_server_id, last_observed_at, last_synced_at
            FROM machines {where} ORDER BY external_uid
            """,
            tuple(params),
        ).fetchall()
        return [self._row_to_machine(r) for r in rows]
