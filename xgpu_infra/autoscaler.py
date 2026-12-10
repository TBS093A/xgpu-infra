"""Physical Fleet Autoscaler — FleetReconciler (Stage F1: C02).

Design invariants (per C02):
- Strictly decoupled from ``ReplicaAutoscaler`` and scheduler placement transactions: operates on
  immutable snapshots of pending queue demand and current fleet state, issuing idempotent cloud
  provisioning / termination calls out-of-band.
- Backlog capacity planning: calculates needed GPU/CPU/RAM nodes from pending demands, warm pool
  targets, ``min_hosts`` / ``max_hosts``, scale-up/scale-down cooldowns, idle host TTL shutdown,
  and hourly cost caps (integrating B02 budget guardrails).
- CRITICAL safety rule: ``PENDING`` workloads caused by ACL denial, policy blocks, quota/budget
  limits, or application/image errors MUST NEVER trigger cloud VM provisioning.
- Observe-only hosts and hosts with active jobs are NEVER terminated by idle TTL scale-down.
"""

from __future__ import annotations

import enum
import math
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any

from xgpu_infra.cloud import (
    CloudLifecycleService,
    ComputeProviderPort,
    ComputeSku,
)


class PendingReason(enum.StrEnum):
    """Structured wait reason from XGPU scheduler (S04)."""

    INSUFFICIENT_CAPACITY = "INSUFFICIENT_CAPACITY"
    ACL_DENIED = "ACL_DENIED"
    POLICY_BLOCKED = "POLICY_BLOCKED"
    QUOTA_EXCEEDED = "QUOTA_EXCEEDED"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"
    APPLICATION_ERROR = "APPLICATION_ERROR"
    IMAGE_PULL_ERROR = "IMAGE_PULL_ERROR"


class ScaleAction(enum.StrEnum):
    NOOP = "NOOP"
    SCALE_UP = "SCALE_UP"
    SCALE_DOWN = "SCALE_DOWN"


@dataclass(frozen=True)
class PendingWorkloadDemand:
    """Single queued job or replica waiting for scheduling (R01 + S04)."""

    workload_id: str
    pool_id: str
    reason: PendingReason
    gpu_count: int = 1
    cpu_cores: int = 4
    ram_mb: int = 16384
    gpu_model: str | None = None


@dataclass(frozen=True)
class HostCapacityState:
    """Observed state of a physical/cloud host in a pool."""

    instance_id: str
    pool_id: str
    managed_by_autoscaler: bool
    active_jobs: int
    idle_since: datetime | None = None
    hourly_price_usd: float = 0.0
    healthy: bool = True


@dataclass(frozen=True)
class FleetPoolPolicy:
    """Declarative autoscaling policy for a physical GPU pool (C02)."""

    pool_id: str
    account_id: str
    site: str
    sku_id: str
    min_hosts: int = 0
    max_hosts: int = 10
    warm_pool_size: int = 0
    scale_up_cooldown_seconds: int = 120
    scale_down_cooldown_seconds: int = 300
    idle_ttl_seconds: int = 600
    max_hourly_spend_usd: float | None = None
    otlp_gateway_endpoint: str = "https://otlp.xgpu.internal:4318"
    ssh_key_secret: str = "secret://infra/ssh-key"
    agent_token_secret: str = "secret://infra/agent-token"

    def __post_init__(self) -> None:
        if self.min_hosts < 0:
            raise ValueError("min_hosts must be >= 0")
        if self.max_hosts < self.min_hosts:
            raise ValueError("max_hosts must be >= min_hosts")
        if self.warm_pool_size < 0:
            raise ValueError("warm_pool_size must be >= 0")
        if self.warm_pool_size > self.max_hosts:
            raise ValueError("warm_pool_size cannot exceed max_hosts")
        if self.scale_up_cooldown_seconds < 0 or self.scale_down_cooldown_seconds < 0:
            raise ValueError("cooldown seconds must be >= 0")
        if self.idle_ttl_seconds < 0:
            raise ValueError("idle_ttl_seconds must be >= 0")
        if self.max_hourly_spend_usd is not None and self.max_hourly_spend_usd < 0:
            raise ValueError("max_hourly_spend_usd must be >= 0")


@dataclass(frozen=True)
class ReconcileDecision:
    """Auditable outcome of a single FleetReconciler cycle for a pool."""

    pool_id: str
    action: ScaleAction
    provisioned_instance_ids: tuple[str, ...] = ()
    terminated_instance_ids: tuple[str, ...] = ()
    desired_hosts: int = 0
    current_hosts: int = 0
    eligible_pending_count: int = 0
    ignored_demands: tuple[dict[str, str], ...] = ()
    reason: str = "steady"
    cost_cap_blocked: bool = False
    projected_hourly_spend_usd: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "pool_id": self.pool_id,
            "action": self.action.value,
            "provisioned_instance_ids": list(self.provisioned_instance_ids),
            "terminated_instance_ids": list(self.terminated_instance_ids),
            "desired_hosts": self.desired_hosts,
            "current_hosts": self.current_hosts,
            "eligible_pending_count": self.eligible_pending_count,
            "ignored_demands": list(self.ignored_demands),
            "reason": self.reason,
            "cost_cap_blocked": self.cost_cap_blocked,
            "projected_hourly_spend_usd": round(self.projected_hourly_spend_usd, 4),
        }


@dataclass
class _PoolCooldownState:
    last_scale_up_at: datetime | None = None
    last_scale_down_at: datetime | None = None
    cycle_seq: int = 0


class FleetReconciler:
    """Out-of-band physical fleet autoscaler reconciling GPU pool capacity (C02)."""

    def __init__(
        self,
        *,
        provider: ComputeProviderPort,
        lifecycle: CloudLifecycleService | None = None,
        on_drain_host: Callable[[str], None] | None = None,
    ) -> None:
        self.provider = provider
        self.lifecycle = lifecycle
        self.on_drain_host = on_drain_host
        self._cooldowns: dict[str, _PoolCooldownState] = {}
        self.history: list[ReconcileDecision] = []

    def _sku_map(self) -> dict[str, ComputeSku]:
        return {sku.sku_id: sku for sku in self.provider.list_skus()}

    def _state(self, pool_id: str) -> _PoolCooldownState:
        return self._cooldowns.setdefault(pool_id, _PoolCooldownState())

    def _compute_needed_hosts_for_backlog(
        self,
        eligible: list[PendingWorkloadDemand],
        sku: ComputeSku,
    ) -> int:
        if not eligible:
            return 0
        total_gpus = sum(max(0, d.gpu_count) for d in eligible)
        total_cpu = sum(max(0, d.cpu_cores) for d in eligible)
        total_ram = sum(max(0, d.ram_mb) for d in eligible)

        by_gpu = math.ceil(total_gpus / max(1, sku.gpu_count)) if total_gpus > 0 else 0
        by_cpu = math.ceil(total_cpu / max(1, sku.cpu_cores)) if total_cpu > 0 else 0
        by_ram = math.ceil(total_ram / max(1, sku.ram_mb)) if total_ram > 0 else 0
        return max(1, by_gpu, by_cpu, by_ram)

    def _provision_one(
        self,
        *,
        policy: FleetPoolPolicy,
        idempotency_key: str,
    ) -> str:
        if self.lifecycle is not None:
            result = self.lifecycle.provision_and_bootstrap(
                account_id=policy.account_id,
                sku_id=policy.sku_id,
                site=policy.site,
                idempotency_key=idempotency_key,
                otlp_gateway_endpoint=policy.otlp_gateway_endpoint,
                ssh_key_secret=policy.ssh_key_secret,
                agent_token_secret=policy.agent_token_secret,
            )
            return str(result["instance"]["instance_id"])
        raise RuntimeError("CloudLifecycleService is required to provision hosts")

    def reconcile_pool(
        self,
        *,
        policy: FleetPoolPolicy,
        hosts: list[HostCapacityState],
        pending_demands: list[PendingWorkloadDemand],
        now: datetime | None = None,
        cycle_id: str | None = None,
    ) -> ReconcileDecision:
        """Run one idempotent reconciliation cycle for a single physical pool."""
        ts = now or datetime.now(UTC)
        state = self._state(policy.pool_id)
        state.cycle_seq += 1
        effective_cycle = cycle_id or f"c{state.cycle_seq}"

        sku = self._sku_map().get(policy.sku_id)
        if sku is None:
            raise ValueError(f"Unknown SKU {policy.sku_id!r} for pool {policy.pool_id!r}")

        pool_hosts = [h for h in hosts if h.pool_id == policy.pool_id]
        pool_demands = [d for d in pending_demands if d.pool_id == policy.pool_id]

        # Strict C02 safety boundary: only INSUFFICIENT_CAPACITY triggers scale-up.
        eligible: list[PendingWorkloadDemand] = []
        ignored: list[dict[str, str]] = []
        for demand in pool_demands:
            if demand.reason == PendingReason.INSUFFICIENT_CAPACITY:
                eligible.append(demand)
            else:
                ignored.append({"workload_id": demand.workload_id, "reason": demand.reason.value})

        current_hosts = len(pool_hosts)
        idle_hosts = [h for h in pool_hosts if h.active_jobs == 0 and h.healthy]
        busy_hosts = [h for h in pool_hosts if h.active_jobs > 0]
        current_spend = sum(
            h.hourly_price_usd if h.hourly_price_usd > 0 else sku.hourly_price_usd for h in pool_hosts
        )

        # Desired host count from min_hosts, warm pool buffer, and eligible backlog.
        backlog_nodes = self._compute_needed_hosts_for_backlog(eligible, sku)
        warm_deficit = max(0, policy.warm_pool_size - len(idle_hosts))
        min_deficit = max(0, policy.min_hosts - current_hosts)
        raw_add = max(backlog_nodes, warm_deficit, min_deficit)
        max_add = max(0, policy.max_hosts - current_hosts)
        desired_hosts = min(policy.max_hosts, max(policy.min_hosts, current_hosts + raw_add))

        # 1. Scale-up path
        planned_add = min(raw_add, max_add)
        if planned_add > 0:
            if (
                state.last_scale_up_at is not None
                and (ts - state.last_scale_up_at) < timedelta(seconds=policy.scale_up_cooldown_seconds)
            ):
                decision = ReconcileDecision(
                    pool_id=policy.pool_id,
                    action=ScaleAction.NOOP,
                    desired_hosts=desired_hosts,
                    current_hosts=current_hosts,
                    eligible_pending_count=len(eligible),
                    ignored_demands=tuple(ignored),
                    reason="SCALE_UP_COOLDOWN_ACTIVE",
                    projected_hourly_spend_usd=current_spend,
                )
                self.history.append(decision)
                return decision

            cost_cap_blocked = False
            if policy.max_hourly_spend_usd is not None:
                remaining_budget = max(0.0, policy.max_hourly_spend_usd - current_spend)
                affordable = (
                    int(remaining_budget // sku.hourly_price_usd) if sku.hourly_price_usd > 0 else planned_add
                )
                if affordable < planned_add:
                    cost_cap_blocked = True
                    planned_add = max(0, affordable)

            if planned_add == 0:
                decision = ReconcileDecision(
                    pool_id=policy.pool_id,
                    action=ScaleAction.NOOP,
                    desired_hosts=desired_hosts,
                    current_hosts=current_hosts,
                    eligible_pending_count=len(eligible),
                    ignored_demands=tuple(ignored),
                    reason="COST_CAP_REACHED",
                    cost_cap_blocked=True,
                    projected_hourly_spend_usd=current_spend,
                )
                self.history.append(decision)
                return decision

            provisioned: list[str] = []
            for idx in range(planned_add):
                idem = f"autoscale:{policy.pool_id}:{effective_cycle}:{idx}"
                inst_id = self._provision_one(policy=policy, idempotency_key=idem)
                provisioned.append(inst_id)

            state.last_scale_up_at = ts
            new_spend = current_spend + len(provisioned) * sku.hourly_price_usd
            decision = ReconcileDecision(
                pool_id=policy.pool_id,
                action=ScaleAction.SCALE_UP,
                provisioned_instance_ids=tuple(provisioned),
                desired_hosts=current_hosts + len(provisioned),
                current_hosts=current_hosts,
                eligible_pending_count=len(eligible),
                ignored_demands=tuple(ignored),
                reason="BACKLOG_CAPACITY" if backlog_nodes > 0 else "WARM_OR_MIN_POOL",
                cost_cap_blocked=cost_cap_blocked,
                projected_hourly_spend_usd=new_spend,
            )
            self.history.append(decision)
            return decision

        # 2. Scale-down path (only when no eligible pending demand exists)
        if not eligible:
            # Candidate hosts must be managed, idle, and past idle_ttl_seconds.
            ttl_delta = timedelta(seconds=policy.idle_ttl_seconds)
            reclaimable = [
                h
                for h in pool_hosts
                if h.managed_by_autoscaler
                and h.active_jobs == 0
                and h.idle_since is not None
                and (ts - h.idle_since) >= ttl_delta
            ]
            # Sort oldest idle first for deterministic reclamation.
            reclaimable.sort(key=lambda h: h.idle_since or ts)

            # Respect both min_hosts and warm_pool_size floors.
            floor_total = max(policy.min_hosts, len(busy_hosts) + policy.warm_pool_size)
            removable_budget = max(0, current_hosts - floor_total)
            to_terminate = reclaimable[:removable_budget]

            if to_terminate:
                if (
                    state.last_scale_down_at is not None
                    and (ts - state.last_scale_down_at)
                    < timedelta(seconds=policy.scale_down_cooldown_seconds)
                ):
                    decision = ReconcileDecision(
                        pool_id=policy.pool_id,
                        action=ScaleAction.NOOP,
                        desired_hosts=current_hosts - len(to_terminate),
                        current_hosts=current_hosts,
                        eligible_pending_count=0,
                        ignored_demands=tuple(ignored),
                        reason="SCALE_DOWN_COOLDOWN_ACTIVE",
                        projected_hourly_spend_usd=current_spend,
                    )
                    self.history.append(decision)
                    return decision

                terminated: list[str] = []
                for host in to_terminate:
                    if self.on_drain_host is not None:
                        self.on_drain_host(host.instance_id)
                    self.provider.delete_instance(host.instance_id)
                    terminated.append(host.instance_id)

                state.last_scale_down_at = ts
                saved_spend = sum(
                    h.hourly_price_usd if h.hourly_price_usd > 0 else sku.hourly_price_usd for h in to_terminate
                )
                decision = ReconcileDecision(
                    pool_id=policy.pool_id,
                    action=ScaleAction.SCALE_DOWN,
                    terminated_instance_ids=tuple(terminated),
                    desired_hosts=current_hosts - len(terminated),
                    current_hosts=current_hosts,
                    eligible_pending_count=0,
                    ignored_demands=tuple(ignored),
                    reason="IDLE_TTL_EXPIRED",
                    projected_hourly_spend_usd=max(0.0, current_spend - saved_spend),
                )
                self.history.append(decision)
                return decision

        reason = "NON_CAPACITY_PENDING_IGNORED" if ignored and not eligible else "STEADY"
        if raw_add > 0 and max_add == 0:
            reason = "POOL_MAX_HOSTS_REACHED"
        decision = ReconcileDecision(
            pool_id=policy.pool_id,
            action=ScaleAction.NOOP,
            desired_hosts=desired_hosts,
            current_hosts=current_hosts,
            eligible_pending_count=len(eligible),
            ignored_demands=tuple(ignored),
            reason=reason,
            projected_hourly_spend_usd=current_spend,
        )
        self.history.append(decision)
        return decision
