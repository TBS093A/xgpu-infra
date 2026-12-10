"""FastAPI application for the out-of-process xgpu-infra plugin service (INF01, ADR A01/A03/A07)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from xgpu_infra import __version__
from xgpu_infra.collectors import (
    CollectorProfileRequest,
    TargetKind,
    render_collector_profile,
)
from xgpu_infra.domain import ManagementMode
from xgpu_infra.ports import (
    CoreInventoryPort,
    FakeCoreInventoryAdapter,
    HttpCoreInventoryAdapter,
    InventoryStore,
    SqliteInventoryStore,
)
from xgpu_infra.service import InfraInventoryService, ObserveOnlyProtectionError

MANIFEST_PATH = Path(__file__).resolve().parent.parent / "plugin.manifest.json"


class OperationExecuteRequest(BaseModel):
    operation_id: str = Field(min_length=1, max_length=64)
    operation_name: str = Field(min_length=3, max_length=128)
    input: dict[str, Any] = Field(default_factory=dict)


def load_manifest() -> dict[str, Any]:
    return json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))


def build_default_service() -> InfraInventoryService:
    db_path = os.getenv("XGPU_INFRA_DB", ":memory:")
    core_url = os.getenv("XGPU_CORE_URL")
    core_token = os.getenv("XGPU_CORE_TOKEN", "")
    store: InventoryStore = SqliteInventoryStore(db_path)
    core: CoreInventoryPort = (
        HttpCoreInventoryAdapter(core_url, core_token) if core_url else FakeCoreInventoryAdapter()
    )
    return InfraInventoryService(store=store, core=core)


def create_app(service: InfraInventoryService | None = None) -> FastAPI:
    app = FastAPI(title="xgpu-infra", version=__version__)
    svc = service or build_default_service()
    app.state.infra_service = svc

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"status": "ok", "plugin_id": "xgpu-infra", "version": __version__}

    @app.get("/manifest")
    def manifest() -> dict[str, Any]:
        return load_manifest()

    @app.post("/operations/execute")
    def execute_operation(body: OperationExecuteRequest) -> dict[str, Any]:
        op = body.operation_name
        inp = body.input or {}
        try:
            if op == "infra.list_machines":
                items = svc.list_machines(site=inp.get("site"), project_id=inp.get("project_id"))
                return {
                    "status": "SUCCEEDED",
                    "progress": 1.0,
                    "steps": [{"name": "list_machines", "status": "SUCCEEDED"}],
                    "output": {"items": items},
                }

            if op == "infra.import_host":
                mode = ManagementMode(str(inp.get("management_mode", "observe-only")))
                machine, created = svc.import_host(
                    external_uid=str(inp["external_uid"]),
                    name=str(inp["name"]),
                    site=str(inp["site"]),
                    owner_project_id=inp.get("project_id"),
                    pool_id=inp.get("pool_id"),
                    management_mode=mode,
                    online=bool(inp.get("online", True)),
                    address=inp.get("address"),
                    gpu=inp.get("gpu"),
                    cpu=inp.get("cpu"),
                    ram=str(inp.get("ram", "0")),
                    labels=inp.get("labels"),
                )
                return {
                    "status": "SUCCEEDED",
                    "progress": 1.0,
                    "steps": [
                        {"name": "record_machine", "status": "SUCCEEDED"},
                        {"name": "sync_core_api", "status": "SUCCEEDED"},
                    ],
                    "output": {"created": created, "machine": machine.to_dict()},
                }

            if op == "infra.sync_inventory":
                summary = svc.sync_site(str(inp["site"]))
                return {
                    "status": "SUCCEEDED",
                    "progress": 1.0,
                    "steps": [{"name": "sync_site", "status": "SUCCEEDED"}],
                    "output": summary,
                }

            if op == "infra.destroy_machine":
                result = svc.destroy_machine(str(inp["external_uid"]))
                return {
                    "status": "SUCCEEDED",
                    "progress": 1.0,
                    "steps": [{"name": "destroy_machine", "status": "SUCCEEDED"}],
                    "output": result,
                }

            if op == "infra.render_collector_profile":
                profile = render_collector_profile(
                    CollectorProfileRequest(
                        target_kind=TargetKind(str(inp["target_kind"])),
                        site=str(inp["site"]),
                        otlp_gateway_endpoint=str(inp["otlp_gateway_endpoint"]),
                        project_id=inp.get("project_id"),
                        has_nvidia_gpu=bool(inp.get("has_nvidia_gpu", False)),
                        scrape_interval_seconds=int(inp.get("scrape_interval_seconds", 15)),
                        buffer_max_mb=int(inp.get("buffer_max_mb", 256)),
                    )
                )
                return {
                    "status": "SUCCEEDED",
                    "progress": 1.0,
                    "steps": [{"name": "render_collector_profile", "status": "SUCCEEDED"}],
                    "output": profile,
                }
            if op == "infra.scan_source":
                from xgpu_infra.quarantine import (
                    ArtifactKind,
                    QuarantineScanRequest,
                    run_quarantine_scan,
                )

                report = run_quarantine_scan(
                    QuarantineScanRequest(
                        repo_url=str(inp["repo_url"]),
                        commit_sha=str(inp["commit_sha"]),
                        quarantine_dir=str(inp["quarantine_dir"]),
                        artifact_kind=ArtifactKind(str(inp.get("artifact_kind", "repo"))),
                        adapter_version=str(inp.get("adapter_version", "1.0.0")),
                        runtime_profile=str(inp.get("runtime_profile", "untrusted_workload")),
                    )
                )
                return {
                    "status": "SUCCEEDED",
                    "progress": 1.0,
                    "steps": [{"name": "quarantine_scan", "status": "SUCCEEDED"}],
                    "output": report.to_dict(),
                }
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ObserveOnlyProtectionError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        raise HTTPException(status_code=404, detail=f"Unsupported operation: {op}")

    @app.post("/capabilities/{capability_name}")
    def invoke_capability(capability_name: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        body = payload or {}
        if capability_name == "infra.inventory.read":
            return {
                "sites": [s.to_dict() for s in svc.store.list_sites()],
                "machines": svc.list_machines(site=body.get("site"), project_id=body.get("project_id")),
            }
        if capability_name == "infra.collector.profile":
            return render_collector_profile(
                CollectorProfileRequest(
                    target_kind=TargetKind(str(body["target_kind"])),
                    site=str(body["site"]),
                    otlp_gateway_endpoint=str(body["otlp_gateway_endpoint"]),
                    project_id=body.get("project_id"),
                    has_nvidia_gpu=bool(body.get("has_nvidia_gpu", False)),
                    scrape_interval_seconds=int(body.get("scrape_interval_seconds", 15)),
                    buffer_max_mb=int(body.get("buffer_max_mb", 256)),
                )
            )
        if capability_name == "infra.artifact.scan":
            from xgpu_infra.quarantine import (
                ArtifactKind,
                QuarantineScanRequest,
                run_quarantine_scan,
            )

            try:
                report = run_quarantine_scan(
                    QuarantineScanRequest(
                        repo_url=str(body["repo_url"]),
                        commit_sha=str(body["commit_sha"]),
                        quarantine_dir=str(body["quarantine_dir"]),
                        artifact_kind=ArtifactKind(str(body.get("artifact_kind", "repo"))),
                        adapter_version=str(body.get("adapter_version", "1.0.0")),
                        runtime_profile=str(body.get("runtime_profile", "untrusted_workload")),
                    )
                )
                return report.to_dict()
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        if capability_name == "infra.host.import":
            mode = ManagementMode(str(body.get("management_mode", "observe-only")))
            machine, created = svc.import_host(
                external_uid=str(body["external_uid"]),
                name=str(body["name"]),
                site=str(body["site"]),
                owner_project_id=body.get("project_id"),
                management_mode=mode,
                online=bool(body.get("online", True)),
            )
            return {"created": created, "machine": machine.to_dict()}
        if capability_name == "infra.machine.destroy":
            try:
                return svc.destroy_machine(str(body["external_uid"]))
            except ObserveOnlyProtectionError as exc:
                raise HTTPException(status_code=409, detail=str(exc)) from exc
            except KeyError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        raise HTTPException(status_code=404, detail=f"Unknown capability: {capability_name}")

    return app


app = create_app()
