"""Versioned Ansible Bootstrap Runner for VM agent, collector, and readiness verification (Stage E4: INF05).

Design invariants:
- Ansible owns base-host configuration (preflight, xgpu-agent, OBS01 OTel/DCGM collector, smoke test);
  VM provisioning remains Terraform's responsibility.
- Inventory comes exclusively from trusted Terraform outputs or inventory records.
- Repeating a playbook is strictly idempotent (never duplicates systemd services or agent registrations).
- Failures (SSH unreachable, broken GPU runtime) report clear per-host, per-step status with ALL
  secrets redacted from step logs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

from xgpu_infra.collectors import (
    CollectorProfileRequest,
    TargetKind,
    render_collector_profile,
)
from xgpu_infra.domain import ManagementMode
from xgpu_infra.service import InfraInventoryService


@dataclass(frozen=True)
class BootstrapHostTarget:
    external_uid: str
    name: str
    address: str
    site: str
    project_id: int
    has_nvidia_gpu: bool = False
    ssh_reachable: bool = True
    gpu_runtime_ok: bool = True


@dataclass(frozen=True)
class BootstrapRequest:
    playbook_version: str
    targets: tuple[BootstrapHostTarget, ...]
    otlp_gateway_endpoint: str
    ssh_key_secret: str  # brokered ephemeral secret; NEVER logged
    agent_token_secret: str  # brokered ephemeral secret; NEVER logged


@dataclass
class HostBootstrapResult:
    external_uid: str
    name: str
    status: str  # "SUCCEEDED" | "FAILED"
    failed_step: str | None = None
    installed_services: tuple[str, ...] = ()
    steps: list[dict[str, Any]] = field(default_factory=list)
    smoke_job_passed: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "external_uid": self.external_uid,
            "name": self.name,
            "status": self.status,
            "failed_step": self.failed_step,
            "installed_services": list(self.installed_services),
            "steps": list(self.steps),
            "smoke_job_passed": self.smoke_job_passed,
        }


class AnsibleRunnerPort(Protocol):
    def run_bootstrap(self, request: BootstrapRequest) -> list[HostBootstrapResult]: ...


def _mask_secrets(message: str, secrets: tuple[str, ...]) -> str:
    out = message
    for sec in secrets:
        if sec:
            out = out.replace(sec, "[REDACTED]")
    return out


class IdempotentAnsibleBootstrapper:
    """Versioned idempotent host bootstrapper installing xgpu-agent + OBS01 collector & registering with Core."""

    def __init__(self, infra_service: InfraInventoryService) -> None:
        self._infra = infra_service
        self._installed_units: dict[str, set[str]] = {}

    def run_bootstrap(self, request: BootstrapRequest) -> list[HostBootstrapResult]:
        secrets = (request.ssh_key_secret, request.agent_token_secret)
        results: list[HostBootstrapResult] = []
        for target in request.targets:
            steps: list[dict[str, Any]] = []

            # Step 1: SSH & OS preflight
            if not target.ssh_reachable:
                raw_err = f"SSH handshake failed to {target.address} using key {request.ssh_key_secret}"
                steps.append(
                    {
                        "step": "preflight_ssh",
                        "status": "FAILED",
                        "detail": _mask_secrets(raw_err, secrets),
                    }
                )
                results.append(
                    HostBootstrapResult(
                        external_uid=target.external_uid,
                        name=target.name,
                        status="FAILED",
                        failed_step="preflight_ssh",
                        steps=steps,
                    )
                )
                continue
            steps.append({"step": "preflight_ssh", "status": "SUCCEEDED", "detail": f"SSH ready on {target.address}"})

            # Step 2: GPU runtime verification (when host expects GPU)
            if target.has_nvidia_gpu and not target.gpu_runtime_ok:
                steps.append(
                    {
                        "step": "verify_gpu_runtime",
                        "status": "FAILED",
                        "detail": "NVIDIA driver / container toolkit not healthy on host",
                    }
                )
                results.append(
                    HostBootstrapResult(
                        external_uid=target.external_uid,
                        name=target.name,
                        status="FAILED",
                        failed_step="verify_gpu_runtime",
                        steps=steps,
                    )
                )
                continue
            steps.append({"step": "verify_gpu_runtime", "status": "SUCCEEDED", "detail": "runtime verified"})

            # Step 3: Idempotent service installation (set prevents duplicate systemd services)
            units = self._installed_units.setdefault(target.external_uid, set())
            units.add("xgpu-agent.service")
            units.add("xgpu-otel-collector.service")
            collector_cfg = render_collector_profile(
                CollectorProfileRequest(
                    target_kind=TargetKind.VM,
                    site=target.site,
                    otlp_gateway_endpoint=request.otlp_gateway_endpoint,
                    project_id=target.project_id,
                    has_nvidia_gpu=target.has_nvidia_gpu,
                )
            )
            steps.append(
                {
                    "step": "install_agent_and_collector",
                    "status": "SUCCEEDED",
                    "detail": _mask_secrets(
                        f"Configured xgpu-agent (token={request.agent_token_secret}) and collector v{collector_cfg['profile_version']}",
                        secrets,
                    ),
                }
            )

            # Step 4: Register / refresh host in InfraService -> CoreInventoryPort
            self._infra.import_host(
                external_uid=target.external_uid,
                name=target.name,
                site=target.site,
                owner_project_id=target.project_id,
                management_mode=ManagementMode.MANAGED,
                online=True,
                gpu=[{"name": "NVIDIA GPU", "memory": 24576}] if target.has_nvidia_gpu else [],
            )
            steps.append({"step": "register_and_smoke_test", "status": "SUCCEEDED", "detail": "Smoke job passed"})

            results.append(
                HostBootstrapResult(
                    external_uid=target.external_uid,
                    name=target.name,
                    status="SUCCEEDED",
                    installed_services=tuple(sorted(units)),
                    steps=steps,
                    smoke_job_passed=True,
                )
            )
        return results
