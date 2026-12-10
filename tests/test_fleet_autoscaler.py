"""Tests for Stage F1 C02: Physical Fleet Autoscaler (FleetReconciler)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

from xgpu_infra.ansible import IdempotentAnsibleBootstrapper
from xgpu_infra.autoscaler import (
    FleetPoolPolicy,
    FleetReconciler,
    HostCapacityState,
    PendingReason,
    PendingWorkloadDemand,
    ScaleAction,
)
from xgpu_infra.cloud import (
    CloudAccount,
    CloudLifecycleService,
    InstanceState,
    SingleCloudProviderAdapter,
)
from xgpu_infra.ports import FakeCoreInventoryAdapter, SqliteInventoryStore
from xgpu_infra.service import InfraInventoryService


def _build_reconciler() -> tuple[FleetReconciler, SingleCloudProviderAdapter, FleetPoolPolicy]:
    provider = SingleCloudProviderAdapter(provider_name="hetzner-gpu")
    infra = InfraInventoryService(SqliteInventoryStore(":memory:"), FakeCoreInventoryAdapter())
    lifecycle = CloudLifecycleService(
        provider=provider, bootstrapper=IdempotentAnsibleBootstrapper(infra)
    )
    lifecycle.register_account(
        CloudAccount(
            account_id="acc-prod-1",
            provider="hetzner-gpu",
            project_id=42,
            region="eu-central",
            credential_secret_ref="secret://cloud/hetzner-prod",
        )
    )
    drained: list[str] = []
    reconciler = FleetReconciler(provider=provider, lifecycle=lifecycle, on_drain_host=drained.append)
    policy = FleetPoolPolicy(
        pool_id="pool-gpu-a",
        account_id="acc-prod-1",
        site="eu-central-1",
        sku_id="gpu-rtx4090-1x",
        min_hosts=0,
        max_hosts=3,
        warm_pool_size=0,
        scale_up_cooldown_seconds=120,
        scale_down_cooldown_seconds=300,
        idle_ttl_seconds=600,
        max_hourly_spend_usd=5.0,
    )
    return reconciler, provider, policy


def test_c02_scale_up_on_capacity_backlog_respects_max_hosts() -> None:
    reconciler, provider, policy = _build_reconciler()
    t0 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)

    # 5 pending GPU jobs, but pool max_hosts=3 -> provisions exactly 3 hosts.
    demands = [
        PendingWorkloadDemand(
            workload_id=f"job-{i}",
            pool_id="pool-gpu-a",
            reason=PendingReason.INSUFFICIENT_CAPACITY,
            gpu_count=1,
        )
        for i in range(5)
    ]
    decision = reconciler.reconcile_pool(policy=policy, hosts=[], pending_demands=demands, now=t0)
    assert decision.action == ScaleAction.SCALE_UP
    assert len(decision.provisioned_instance_ids) == 3
    assert len(provider.list_live_instances()) == 3
    assert decision.reason == "BACKLOG_CAPACITY"

    # Next reconcile at max_hosts does not exceed pool limit.
    hosts = [
        HostCapacityState(
            instance_id=iid,
            pool_id="pool-gpu-a",
            managed_by_autoscaler=True,
            active_jobs=1,
            hourly_price_usd=0.65,
        )
        for iid in decision.provisioned_instance_ids
    ]
    d2 = reconciler.reconcile_pool(
        policy=policy,
        hosts=hosts,
        pending_demands=demands[:2],
        now=t0 + timedelta(minutes=5),
    )
    assert d2.action == ScaleAction.NOOP
    assert d2.reason == "POOL_MAX_HOSTS_REACHED"


def test_c02_never_scales_on_acl_policy_quota_or_app_error_pending() -> None:
    reconciler, provider, policy = _build_reconciler()
    t0 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)

    non_capacity_demands = [
        PendingWorkloadDemand("job-acl", "pool-gpu-a", PendingReason.ACL_DENIED, gpu_count=4),
        PendingWorkloadDemand("job-pol", "pool-gpu-a", PendingReason.POLICY_BLOCKED, gpu_count=2),
        PendingWorkloadDemand("job-qta", "pool-gpu-a", PendingReason.QUOTA_EXCEEDED, gpu_count=2),
        PendingWorkloadDemand("job-bud", "pool-gpu-a", PendingReason.BUDGET_EXCEEDED, gpu_count=2),
        PendingWorkloadDemand("job-app", "pool-gpu-a", PendingReason.APPLICATION_ERROR, gpu_count=2),
        PendingWorkloadDemand("job-img", "pool-gpu-a", PendingReason.IMAGE_PULL_ERROR, gpu_count=1),
    ]
    decision = reconciler.reconcile_pool(
        policy=policy,
        hosts=[],
        pending_demands=non_capacity_demands,
        now=t0,
    )
    assert decision.action == ScaleAction.NOOP
    assert decision.provisioned_instance_ids == ()
    assert decision.eligible_pending_count == 0
    assert len(decision.ignored_demands) == 6
    assert decision.reason == "NON_CAPACITY_PENDING_IGNORED"
    assert provider.list_live_instances() == []


def test_c02_idle_ttl_shutdown_preserves_busy_observe_only_and_warm_pool() -> None:
    reconciler, provider, _ = _build_reconciler()
    t0 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)

    policy = FleetPoolPolicy(
        pool_id="pool-gpu-a",
        account_id="acc-prod-1",
        site="eu-central-1",
        sku_id="gpu-rtx4090-1x",
        min_hosts=1,
        max_hosts=5,
        warm_pool_size=1,
        scale_up_cooldown_seconds=60,
        scale_down_cooldown_seconds=300,
        idle_ttl_seconds=600,
    )

    # Provision 3 managed hosts via capacity demand
    demands = [
        PendingWorkloadDemand(f"j-{i}", "pool-gpu-a", PendingReason.INSUFFICIENT_CAPACITY, gpu_count=1)
        for i in range(3)
    ]
    up = reconciler.reconcile_pool(policy=policy, hosts=[], pending_demands=demands, now=t0)
    assert len(up.provisioned_instance_ids) == 3
    h0, h1, h2 = up.provisioned_instance_ids

    # 15 minutes later: h0 & h1 are idle past TTL (600s), h2 is busy; observe-only host also idle.
    # Because warm_pool_size=1 and 1 host is busy, floor_total = max(min_hosts=1, busy=1 + warm=1) = 2
    # Total hosts=4 (3 managed + 1 observe-only) -> can remove 2 idle managed hosts (h0, h1)!
    t1 = t0 + timedelta(minutes=15)
    hosts = [
        HostCapacityState(h0, "pool-gpu-a", True, active_jobs=0, idle_since=t0 + timedelta(minutes=1)),
        HostCapacityState(h1, "pool-gpu-a", True, active_jobs=0, idle_since=t0 + timedelta(minutes=2)),
        HostCapacityState(h2, "pool-gpu-a", True, active_jobs=1, idle_since=None),
        HostCapacityState("baremetal-obs-1", "pool-gpu-a", False, active_jobs=0, idle_since=t0),
    ]
    down = reconciler.reconcile_pool(policy=policy, hosts=hosts, pending_demands=[], now=t1)
    assert down.action == ScaleAction.SCALE_DOWN
    assert set(down.terminated_instance_ids) == {h0, h1}
    assert "baremetal-obs-1" not in down.terminated_instance_ids
    assert h2 not in down.terminated_instance_ids
    # Verify real provider deleted h0 and h1 and kept h2 running
    live_ids = {inst.instance_id for inst in provider.list_live_instances()}
    assert live_ids == {h2}
    assert provider._instances[h0].state == InstanceState.DELETED


def test_c02_cooldown_and_cost_cap_guardrails() -> None:
    reconciler, provider, _ = _build_reconciler()
    t0 = datetime(2026, 12, 10, 12, 0, 0, tzinfo=UTC)

    # Cost cap $1.30/h with RTX 4090 @ $0.65/h -> allows at most 2 hosts even though max_hosts=5.
    policy = FleetPoolPolicy(
        pool_id="pool-gpu-a",
        account_id="acc-prod-1",
        site="eu-central-1",
        sku_id="gpu-rtx4090-1x",
        min_hosts=0,
        max_hosts=5,
        scale_up_cooldown_seconds=120,
        scale_down_cooldown_seconds=300,
        idle_ttl_seconds=600,
        max_hourly_spend_usd=1.30,
    )
    demands = [
        PendingWorkloadDemand(f"j-{i}", "pool-gpu-a", PendingReason.INSUFFICIENT_CAPACITY, gpu_count=1)
        for i in range(4)
    ]
    d1 = reconciler.reconcile_pool(policy=policy, hosts=[], pending_demands=demands, now=t0)
    assert d1.action == ScaleAction.SCALE_UP
    assert len(d1.provisioned_instance_ids) == 2
    assert d1.cost_cap_blocked is True

    hosts = [
        HostCapacityState(iid, "pool-gpu-a", True, active_jobs=1, hourly_price_usd=0.65)
        for iid in d1.provisioned_instance_ids
    ]
    # Within 120s cooldown -> blocked by cooldown first.
    d2 = reconciler.reconcile_pool(
        policy=policy,
        hosts=hosts,
        pending_demands=demands[:1],
        now=t0 + timedelta(seconds=30),
    )
    assert d2.action == ScaleAction.NOOP
    assert d2.reason == "SCALE_UP_COOLDOWN_ACTIVE"

    # After cooldown expires -> blocked by cost cap.
    d3 = reconciler.reconcile_pool(
        policy=policy,
        hosts=hosts,
        pending_demands=demands[:1],
        now=t0 + timedelta(seconds=180),
    )
    assert d3.action == ScaleAction.NOOP
    assert d3.reason == "COST_CAP_REACHED"
    assert d3.cost_cap_blocked is True
    assert len(provider.list_live_instances()) == 2
