"""Site-isolated Infrastructure Runners with pinned tool images and lease locks (Stage E4: INF02).

Security & reliability invariants:
- Separate from GPU training workers; can run OUTSIDE a managed Kubernetes cluster to repair it.
- Tool container image must be digest-pinned (``@sha256:...``), never a mutable tag.
- Runners receive short-lived, project/site-scoped secret references — never global multi-cloud credentials.
- Single-active-run lease per ``(site, resource_key)`` prevents runner restarts from triggering an
  uncontrolled second ``apply``.
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any


class RunnerPolicyError(PermissionError):
    """Raised when an infra runner violates site, project, image-pinning, or lease rules."""


class RunnerLeaseConflictError(RuntimeError):
    """Raised when a conflicting run already holds the lease for a site/state key."""


class RunnerStatus(str, enum.Enum):
    IDLE = "IDLE"
    BUSY = "BUSY"
    OFFLINE = "OFFLINE"


@dataclass(frozen=True)
class InfraRunnerSpec:
    runner_id: str
    site: str
    project_id: int
    tool_image_ref: str  # MUST be @sha256:... pinned
    allowed_secret_refs: tuple[str, ...] = ()
    outside_target_k8s_cluster: bool = True
    capabilities: tuple[str, ...] = ("terraform", "ansible", "kubespray")

    def __post_init__(self) -> None:
        if "@sha256:" not in self.tool_image_ref:
            raise RunnerPolicyError(
                f"InfraRunner {self.runner_id!r} must use a digest-pinned tool image (@sha256:...)"
            )


@dataclass
class RunnerRunLease:
    run_id: str
    runner_id: str
    site: str
    project_id: int
    resource_key: str
    acquired_at: datetime = field(default_factory=lambda: datetime.now(UTC))
    completed: bool = False
    requires_reconciliation: bool = False


class SiteRunnerRegistry:
    """Authorizes site-scoped runners and serializes mutating infra runs across restarts (INF02)."""

    def __init__(self) -> None:
        self._runners: dict[str, InfraRunnerSpec] = {}
        self._active_leases: dict[tuple[str, str], RunnerRunLease] = {}
        self._completed_runs: set[str] = set()

    def register(self, spec: InfraRunnerSpec) -> InfraRunnerSpec:
        self._runners[spec.runner_id] = spec
        return spec

    def authorize_run(
        self,
        *,
        runner_id: str,
        run_id: str,
        site: str,
        project_id: int,
        resource_key: str,
        requested_secret_refs: tuple[str, ...] = (),
    ) -> RunnerRunLease:
        spec = self._runners.get(runner_id)
        if spec is None:
            raise RunnerPolicyError(f"Unknown infra runner {runner_id!r}")
        if spec.site != site:
            raise RunnerPolicyError(
                f"Runner {runner_id!r} is bound to site {spec.site!r}, cannot execute on site {site!r}"
            )
        if spec.project_id != project_id:
            raise RunnerPolicyError(
                f"Runner {runner_id!r} belongs to project {spec.project_id}, cannot access project {project_id}"
            )
        unauthorized_secrets = [s for s in requested_secret_refs if s not in spec.allowed_secret_refs]
        if unauthorized_secrets:
            raise RunnerPolicyError(
                f"Runner {runner_id!r} is not delegated secret ref(s): {', '.join(unauthorized_secrets)}"
            )
        if run_id in self._completed_runs:
            raise RunnerLeaseConflictError(f"Run {run_id!r} already completed; refusing duplicate replay")

        lock_key = (site, resource_key)
        existing = self._active_leases.get(lock_key)
        if existing is not None and not existing.completed:
            if existing.requires_reconciliation:
                raise RunnerLeaseConflictError(
                    f"Previous run {existing.run_id!r} on {lock_key} was interrupted; reconcile state before retry"
                )
            raise RunnerLeaseConflictError(
                f"Conflicting run {existing.run_id!r} currently holds lease for {lock_key}"
            )

        lease = RunnerRunLease(
            run_id=run_id,
            runner_id=runner_id,
            site=site,
            project_id=project_id,
            resource_key=resource_key,
        )
        self._active_leases[lock_key] = lease
        return lease

    def complete_run(self, lease: RunnerRunLease) -> None:
        lease.completed = True
        self._completed_runs.add(lease.run_id)
        self._active_leases.pop((lease.site, lease.resource_key), None)

    def mark_interrupted(self, lease: RunnerRunLease) -> None:
        """Mark an interrupted runner lease so a restart cannot blindly fire a second apply (INF02)."""
        lease.requires_reconciliation = True

    def clear_reconciled(self, *, site: str, resource_key: str) -> None:
        self._active_leases.pop((site, resource_key), None)

    def list_runners(self, *, site: str | None = None, project_id: int | None = None) -> list[dict[str, Any]]:
        out = []
        for spec in self._runners.values():
            if site is not None and spec.site != site:
                continue
            if project_id is not None and spec.project_id != project_id:
                continue
            out.append(
                {
                    "runner_id": spec.runner_id,
                    "site": spec.site,
                    "project_id": spec.project_id,
                    "tool_image_ref": spec.tool_image_ref,
                    "outside_target_k8s_cluster": spec.outside_target_k8s_cluster,
                    "capabilities": list(spec.capabilities),
                }
            )
        return out
