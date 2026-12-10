"""Terraform Stack, Remote Locked State Backend, Digest-Pinned Plan/Apply, Drift & Recovery (Stage E4: INF03 + INF04).

Design invariants:
- ``InfrastructureStack`` binds repo/path/40-char SHA, Terraform version, provider lockfile digest,
  non-secret vars, ``SecretRef`` names, and remote state backend/key.
- Remote state is serialized via explicit backend locks; UI/MCP/repo NEVER receive raw secrets or
  raw ``tfstate`` JSON (only lineage, serial, and filtered change summaries).
- Two-stage ``plan`` -> ``approve`` -> ``apply`` bound cryptographically to ``plan_digest``,
  ``state_lineage``, ``state_serial``, ``project_id``, and TTL.
- Partial/interrupted apply locks the stack into ``NEEDS_RECONCILIATION`` until reconciled.
- Drift checks report discrepancies visibly without automatic destructive remediation.
- ``destroy`` strictly protects ``observe-only`` and foreign-project machines.
"""

from __future__ import annotations

import enum
import hashlib
import json
import re
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Protocol

from xgpu_infra.domain import ManagementMode
from xgpu_infra.service import ObserveOnlyProtectionError

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")
_SENSITIVE_KEYS: frozenset[str] = frozenset({"password", "secret", "token", "private_key", "api_key", "access_key"})


class StateLockConflictError(RuntimeError):
    """Raised when another apply already holds the remote Terraform backend state lock."""


class PlanValidationError(PermissionError):
    """Raised when apply is attempted with an unapproved, expired, stale, or mismatched plan."""


class StackRecoveryRequiredError(RuntimeError):
    """Raised when a stack had a partial/interrupted apply and must be reconciled before retrying."""


class StackStatus(str, enum.Enum):
    READY = "READY"
    NEEDS_RECONCILIATION = "NEEDS_RECONCILIATION"


@dataclass
class StateRecord:
    state_key: str
    lineage: str
    serial: int
    resources: dict[str, dict[str, Any]] = field(default_factory=dict)  # address -> non-secret attributes
    encrypted: bool = True
    versioned: bool = True


class StateBackendPort(Protocol):
    """Port for encrypted, versioned, locked remote Terraform state backends (INF03)."""

    def read_state(self, state_key: str) -> StateRecord: ...
    def acquire_lock(self, state_key: str, holder_id: str) -> None: ...
    def release_lock(self, state_key: str, holder_id: str) -> None: ...
    def commit_state(self, state_key: str, holder_id: str, new_resources: dict[str, dict[str, Any]]) -> StateRecord: ...


class InMemoryLockedStateBackend:
    """Deterministic encrypted/versioned remote state backend with atomic locking for lab & tests."""

    def __init__(self) -> None:
        self._states: dict[str, StateRecord] = {}
        self._locks: dict[str, str] = {}

    def read_state(self, state_key: str) -> StateRecord:
        if state_key not in self._states:
            self._states[state_key] = StateRecord(
                state_key=state_key,
                lineage=str(uuid.uuid4()),
                serial=0,
            )
        return self._states[state_key]

    def acquire_lock(self, state_key: str, holder_id: str) -> None:
        current = self._locks.get(state_key)
        if current is not None and current != holder_id:
            raise StateLockConflictError(
                f"Remote state {state_key!r} is locked by {current!r}; concurrent apply serialized"
            )
        self._locks[state_key] = holder_id

    def release_lock(self, state_key: str, holder_id: str) -> None:
        if self._locks.get(state_key) == holder_id:
            self._locks.pop(state_key, None)

    def commit_state(self, state_key: str, holder_id: str, new_resources: dict[str, dict[str, Any]]) -> StateRecord:
        if self._locks.get(state_key) != holder_id:
            raise StateLockConflictError(f"Lock holder {holder_id!r} does not hold lock for {state_key!r}")
        rec = self.read_state(state_key)
        rec.serial += 1
        rec.resources = {k: dict(v) for k, v in new_resources.items()}
        return rec


def _redact_attrs(attrs: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in attrs.items():
        if any(tok in k.lower() for tok in _SENSITIVE_KEYS):
            out[k] = "[REDACTED]"
        else:
            out[k] = v
    return out


@dataclass
class InfrastructureStack:
    stack_id: str
    project_id: int
    site: str
    repo_url: str
    path: str
    commit_sha: str
    terraform_version: str
    provider_lockfile_digest: str
    backend_ref: str
    state_key: str
    variables: dict[str, Any] = field(default_factory=dict)
    secret_refs: tuple[str, ...] = ()
    status: StackStatus = StackStatus.READY

    def __post_init__(self) -> None:
        if not _SHA_RE.match(self.commit_sha):
            raise ValueError(f"InfrastructureStack commit_sha must be 40-char lowercase hex SHA, got {self.commit_sha!r}")


@dataclass
class SavedTerraformPlan:
    plan_id: str
    stack_id: str
    project_id: int
    commit_sha: str
    state_lineage: str
    state_serial: int
    plan_digest: str
    desired_resources: dict[str, dict[str, Any]]
    filtered_changes: list[dict[str, Any]]
    created_at: datetime
    expires_at: datetime
    approved_by: str | None = None
    approved_digest: str | None = None
    applied: bool = False

    def public_summary(self) -> dict[str, Any]:
        """Safe view for UI/MCP: contains digest, lineage/serial, and filtered diff — NEVER raw tfstate or secrets."""
        return {
            "plan_id": self.plan_id,
            "stack_id": self.stack_id,
            "project_id": self.project_id,
            "commit_sha": self.commit_sha,
            "state_lineage": self.state_lineage,
            "state_serial": self.state_serial,
            "plan_digest": self.plan_digest,
            "changes": list(self.filtered_changes),
            "approved_by": self.approved_by,
            "applied": self.applied,
            "expires_at": self.expires_at.isoformat(),
        }


class TerraformService:
    """Two-stage plan/apply Terraform orchestration with state locking, drift detection & recovery (INF03 + INF04)."""

    def __init__(self, backend: StateBackendPort | None = None) -> None:
        self.backend: StateBackendPort = backend or InMemoryLockedStateBackend()
        self._stacks: dict[str, InfrastructureStack] = {}
        self._plans: dict[str, SavedTerraformPlan] = {}

    def register_stack(self, stack: InfrastructureStack) -> InfrastructureStack:
        self._stacks[stack.stack_id] = stack
        self.backend.read_state(stack.state_key)
        return stack

    def get_stack(self, stack_id: str) -> InfrastructureStack:
        stack = self._stacks.get(stack_id)
        if stack is None:
            raise KeyError(f"Unknown stack {stack_id!r}")
        return stack

    def create_plan(
        self,
        *,
        stack_id: str,
        desired_resources: dict[str, dict[str, Any]],
        ttl_minutes: int = 30,
        now: datetime | None = None,
    ) -> SavedTerraformPlan:
        now = now or datetime.now(UTC)
        stack = self.get_stack(stack_id)
        state = self.backend.read_state(stack.state_key)

        changes: list[dict[str, Any]] = []
        all_keys = sorted(set(state.resources) | set(desired_resources))
        for addr in all_keys:
            cur = state.resources.get(addr)
            des = desired_resources.get(addr)
            if cur is None and des is not None:
                changes.append({"address": addr, "action": "create", "after": _redact_attrs(des)})
            elif cur is not None and des is None:
                changes.append({"address": addr, "action": "destroy", "before": _redact_attrs(cur)})
            elif cur != des and cur is not None and des is not None:
                changes.append(
                    {
                        "address": addr,
                        "action": "update",
                        "before": _redact_attrs(cur),
                        "after": _redact_attrs(des),
                    }
                )

        canonical = json.dumps(
            {
                "stack_id": stack.stack_id,
                "project_id": stack.project_id,
                "commit_sha": stack.commit_sha,
                "state_lineage": state.lineage,
                "state_serial": state.serial,
                "changes": changes,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        digest = "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        plan = SavedTerraformPlan(
            plan_id=str(uuid.uuid4()),
            stack_id=stack.stack_id,
            project_id=stack.project_id,
            commit_sha=stack.commit_sha,
            state_lineage=state.lineage,
            state_serial=state.serial,
            plan_digest=digest,
            desired_resources={k: dict(v) for k, v in desired_resources.items()},
            filtered_changes=changes,
            created_at=now,
            expires_at=now + timedelta(minutes=max(1, ttl_minutes)),
        )
        self._plans[plan.plan_id] = plan
        return plan

    def approve_plan(self, *, plan_id: str, expected_digest: str, project_id: int, actor: str) -> SavedTerraformPlan:
        plan = self._plans.get(plan_id)
        if plan is None:
            raise KeyError(f"Unknown plan {plan_id!r}")
        if plan.project_id != project_id:
            raise PlanValidationError("Cross-project plan approval denied")
        if plan.plan_digest != expected_digest:
            raise PlanValidationError("Plan digest mismatch; generate a new plan")
        plan.approved_by = actor
        plan.approved_digest = expected_digest
        return plan

    def apply_plan(
        self,
        *,
        plan_id: str,
        expected_digest: str,
        project_id: int,
        holder_id: str,
        simulate_partial_failure: bool = False,
        now: datetime | None = None,
    ) -> dict[str, Any]:
        now = now or datetime.now(UTC)
        plan = self._plans.get(plan_id)
        if plan is None:
            raise KeyError(f"Unknown plan {plan_id!r}")
        stack = self.get_stack(plan.stack_id)

        if stack.status == StackStatus.NEEDS_RECONCILIATION:
            raise StackRecoveryRequiredError(
                f"Stack {stack.stack_id!r} requires state reconciliation after a prior interrupted apply"
            )
        if plan.project_id != project_id:
            raise PlanValidationError("Cross-project plan apply denied")
        if plan.applied:
            raise PlanValidationError("Plan was already applied; generate a new plan")
        if not plan.approved_by or plan.approved_digest != plan.plan_digest:
            raise PlanValidationError("Plan has not been approved for its current digest")
        if expected_digest != plan.plan_digest:
            raise PlanValidationError("Requested plan_digest does not match saved immutable plan")
        if now >= plan.expires_at:
            raise PlanValidationError("Plan TTL expired; generate and approve a fresh plan")
        if stack.commit_sha != plan.commit_sha:
            raise PlanValidationError("Stack commit_sha changed after plan was generated")

        self.backend.acquire_lock(stack.state_key, holder_id)
        try:
            current_state = self.backend.read_state(stack.state_key)
            if current_state.lineage != plan.state_lineage or current_state.serial != plan.state_serial:
                raise PlanValidationError(
                    f"State serial drifted ({plan.state_serial} -> {current_state.serial}); re-plan required"
                )
            if simulate_partial_failure:
                stack.status = StackStatus.NEEDS_RECONCILIATION
                raise RuntimeError("Simulated runner crash mid-apply; stack marked NEEDS_RECONCILIATION")

            new_state = self.backend.commit_state(stack.state_key, holder_id, plan.desired_resources)
            plan.applied = True
            outputs = {addr: _redact_attrs(attrs) for addr, attrs in new_state.resources.items()}
            return {
                "stack_id": stack.stack_id,
                "plan_id": plan.plan_id,
                "state_lineage": new_state.lineage,
                "state_serial": new_state.serial,
                "outputs": outputs,
            }
        finally:
            self.backend.release_lock(stack.state_key, holder_id)

    def reconcile_state(self, *, stack_id: str, observed_resources: dict[str, dict[str, Any]], holder_id: str) -> StateRecord:
        """Reconcile backend state with real provider observations after an interrupted apply (INF04)."""
        stack = self.get_stack(stack_id)
        self.backend.acquire_lock(stack.state_key, holder_id)
        try:
            updated = self.backend.commit_state(stack.state_key, holder_id, observed_resources)
            stack.status = StackStatus.READY
            return updated
        finally:
            self.backend.release_lock(stack.state_key, holder_id)

    def check_drift(self, *, stack_id: str, live_resources: dict[str, dict[str, Any]]) -> dict[str, Any]:
        """Detect drift visibly WITHOUT performing automatic destructive remediation (INF04)."""
        stack = self.get_stack(stack_id)
        state = self.backend.read_state(stack.state_key)
        drifted: list[dict[str, Any]] = []
        for addr in sorted(set(state.resources) | set(live_resources)):
            expected = state.resources.get(addr)
            actual = live_resources.get(addr)
            if expected != actual:
                drifted.append(
                    {
                        "address": addr,
                        "expected": _redact_attrs(expected) if expected else None,
                        "actual": _redact_attrs(actual) if actual else None,
                    }
                )
        return {
            "stack_id": stack.stack_id,
            "state_serial": state.serial,
            "has_drift": len(drifted) > 0,
            "auto_remediated": False,
            "drifted_resources": drifted,
        }

    def import_resource(
        self,
        *,
        stack_id: str,
        address: str,
        attributes: dict[str, Any],
        holder_id: str,
    ) -> StateRecord:
        """Explicit separate adoption/import operation for an existing resource into Terraform state (INF04)."""
        stack = self.get_stack(stack_id)
        self.backend.acquire_lock(stack.state_key, holder_id)
        try:
            cur = self.backend.read_state(stack.state_key)
            merged = dict(cur.resources)
            merged[address] = dict(attributes)
            return self.backend.commit_state(stack.state_key, holder_id, merged)
        finally:
            self.backend.release_lock(stack.state_key, holder_id)

    def destroy_stack(
        self,
        *,
        stack_id: str,
        project_id: int,
        holder_id: str,
    ) -> dict[str, Any]:
        """Destroy managed resources in a stack, refusing observe-only or foreign-project resources (INF04)."""
        stack = self.get_stack(stack_id)
        if stack.project_id != project_id:
            raise PlanValidationError("Cross-project destroy denied")
        self.backend.acquire_lock(stack.state_key, holder_id)
        try:
            cur = self.backend.read_state(stack.state_key)
            for addr, attrs in cur.resources.items():
                mode = attrs.get("management_mode", ManagementMode.MANAGED.value)
                owner_proj = attrs.get("project_id", stack.project_id)
                if mode == ManagementMode.OBSERVE_ONLY.value:
                    raise ObserveOnlyProtectionError(
                        f"Resource {addr!r} is observe-only and protected from Terraform destroy"
                    )
                if owner_proj != project_id:
                    raise PlanValidationError(
                        f"Resource {addr!r} belongs to foreign project {owner_proj}, refusing destroy"
                    )
            destroyed = sorted(cur.resources.keys())
            new_state = self.backend.commit_state(stack.state_key, holder_id, {})
            return {
                "stack_id": stack.stack_id,
                "destroyed": destroyed,
                "state_serial": new_state.serial,
            }
        finally:
            self.backend.release_lock(stack.state_key, holder_id)
