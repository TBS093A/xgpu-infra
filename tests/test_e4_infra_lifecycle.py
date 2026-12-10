"""Comprehensive tests for Stage E4: INF02 (Site Runners), INF03/INF04 (Terraform), INF05 (Ansible), C01 (Cloud)."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from xgpu_infra.ansible import (
    BootstrapHostTarget,
    BootstrapRequest,
    IdempotentAnsibleBootstrapper,
)
from xgpu_infra.cloud import (
    CloudAccount,
    CloudLifecycleService,
    InstanceState,
    SingleCloudProviderAdapter,
)
from xgpu_infra.domain import ManagementMode
from xgpu_infra.ports import FakeCoreInventoryAdapter, SqliteInventoryStore
from xgpu_infra.runner import (
    InfraRunnerSpec,
    RunnerLeaseConflictError,
    RunnerPolicyError,
    SiteRunnerRegistry,
)
from xgpu_infra.service import InfraInventoryService, ObserveOnlyProtectionError
from xgpu_infra.terraform import (
    InfrastructureStack,
    PlanValidationError,
    StackRecoveryRequiredError,
    StateLockConflictError,
    TerraformService,
)

SHA_A = "a" * 40
SHA_B = "b" * 40
IMG_PINNED = "registry.internal/xgpu/infra-runner@sha256:" + "1" * 64


def test_inf02_site_runner_isolation_pinned_image_and_restart_lease_safety():
    """INF02: Runner enforces pinned image, site/project/secret isolation, and blocks duplicate apply after crash."""
    with pytest.raises(RunnerPolicyError, match="digest-pinned"):
        InfraRunnerSpec(runner_id="bad", site="lab-1", project_id=1, tool_image_ref="infra-runner:latest")

    reg = SiteRunnerRegistry()
    reg.register(
        InfraRunnerSpec(
            runner_id="runner-lab-1",
            site="lab-1",
            project_id=10,
            tool_image_ref=IMG_PINNED,
            allowed_secret_refs=("ssh-key-lab1", "hetzner-token"),
            outside_target_k8s_cluster=True,
        )
    )

    # Wrong site, wrong project, or undelegated secret -> rejected
    with pytest.raises(RunnerPolicyError):
        reg.authorize_run(runner_id="runner-lab-1", run_id="r1", site="lab-2", project_id=10, resource_key="st-1")
    with pytest.raises(RunnerPolicyError):
        reg.authorize_run(runner_id="runner-lab-1", run_id="r2", site="lab-1", project_id=99, resource_key="st-1")
    with pytest.raises(RunnerPolicyError):
        reg.authorize_run(
            runner_id="runner-lab-1",
            run_id="r3",
            site="lab-1",
            project_id=10,
            resource_key="st-1",
            requested_secret_refs=("global-aws-admin",),
        )

    # Authorized run acquires lease; concurrent or interrupted restart cannot blindly trigger a second apply
    lease = reg.authorize_run(
        runner_id="runner-lab-1",
        run_id="run-100",
        site="lab-1",
        project_id=10,
        resource_key="tf/lab1",
        requested_secret_refs=("ssh-key-lab1",),
    )
    with pytest.raises(RunnerLeaseConflictError):
        reg.authorize_run(runner_id="runner-lab-1", run_id="run-101", site="lab-1", project_id=10, resource_key="tf/lab1")

    reg.mark_interrupted(lease)
    with pytest.raises(RunnerLeaseConflictError, match="reconcile"):
        reg.authorize_run(runner_id="runner-lab-1", run_id="run-102", site="lab-1", project_id=10, resource_key="tf/lab1")

    reg.clear_reconciled(site="lab-1", resource_key="tf/lab1")
    lease2 = reg.authorize_run(runner_id="runner-lab-1", run_id="run-103", site="lab-1", project_id=10, resource_key="tf/lab1")
    reg.complete_run(lease2)


def test_inf03_inf04_terraform_plan_digest_lock_drift_recovery_and_observe_only_protection():
    """INF03 + INF04: Redacted plan bound to SHA/lineage/serial/digest/TTL, backend lock, drift visibility, crash recovery & destroy guard."""
    tf = TerraformService()
    stack = tf.register_stack(
        InfrastructureStack(
            stack_id="lab-gpu-stack",
            project_id=10,
            site="lab-1",
            repo_url="https://github.com/example/infra",
            path="stacks/lab-gpu",
            commit_sha=SHA_A,
            terraform_version="1.9.8",
            provider_lockfile_digest="sha256:" + "f" * 64,
            backend_ref="s3://xgpu-tfstate/lab-gpu",
            state_key="lab-1/gpu.tfstate",
            secret_refs=("hetzner-token",),
        )
    )

    desired = {
        "vm.gpu_01": {"cpu": 16, "gpu": "RTX 4090", "api_key": "super-secret-value", "management_mode": "managed", "project_id": 10}
    }
    now = datetime.now(UTC)
    plan = tf.create_plan(stack_id=stack.stack_id, desired_resources=desired, ttl_minutes=30, now=now)
    summary = plan.public_summary()
    assert summary["commit_sha"] == SHA_A
    assert summary["state_serial"] == 0
    assert summary["changes"][0]["after"]["api_key"] == "[REDACTED]"  # secrets never leak into UI/MCP!

    # Unapproved plan cannot apply
    with pytest.raises(PlanValidationError):
        tf.apply_plan(plan_id=plan.plan_id, expected_digest=plan.plan_digest, project_id=10, holder_id="h1", now=now)

    # Approve plan; wrong digest or expired TTL fails
    tf.approve_plan(plan_id=plan.plan_id, expected_digest=plan.plan_digest, project_id=10, actor="admin:1")
    with pytest.raises(PlanValidationError):
        tf.apply_plan(plan_id=plan.plan_id, expected_digest="sha256:tampered", project_id=10, holder_id="h1", now=now)
    with pytest.raises(PlanValidationError, match="TTL expired"):
        tf.apply_plan(
            plan_id=plan.plan_id,
            expected_digest=plan.plan_digest,
            project_id=10,
            holder_id="h1",
            now=now + timedelta(minutes=31),
        )

    # Concurrent lock conflict serializes applies to the same remote state
    tf.backend.acquire_lock(stack.state_key, "other-runner")
    with pytest.raises(StateLockConflictError):
        tf.apply_plan(plan_id=plan.plan_id, expected_digest=plan.plan_digest, project_id=10, holder_id="h1", now=now)
    tf.backend.release_lock(stack.state_key, "other-runner")

    # Partial failure marks stack NEEDS_RECONCILIATION -> retry blocked until reconciled
    with pytest.raises(RuntimeError, match="NEEDS_RECONCILIATION"):
        tf.apply_plan(
            plan_id=plan.plan_id,
            expected_digest=plan.plan_digest,
            project_id=10,
            holder_id="h1",
            simulate_partial_failure=True,
            now=now,
        )
    with pytest.raises(StackRecoveryRequiredError):
        tf.apply_plan(plan_id=plan.plan_id, expected_digest=plan.plan_digest, project_id=10, holder_id="h1", now=now)

    # Reconcile state -> fresh plan & apply succeeds
    tf.reconcile_state(stack_id=stack.stack_id, observed_resources={}, holder_id="reconciler")
    plan2 = tf.create_plan(stack_id=stack.stack_id, desired_resources=desired, ttl_minutes=30, now=now)
    tf.approve_plan(plan_id=plan2.plan_id, expected_digest=plan2.plan_digest, project_id=10, actor="admin:1")
    applied = tf.apply_plan(plan_id=plan2.plan_id, expected_digest=plan2.plan_digest, project_id=10, holder_id="h2", now=now)
    assert applied["state_serial"] == 2
    assert applied["outputs"]["vm.gpu_01"]["api_key"] == "[REDACTED]"

    # Drift check reports drift visibly WITHOUT auto-remediation
    drift = tf.check_drift(
        stack_id=stack.stack_id,
        live_resources={"vm.gpu_01": {"cpu": 8, "gpu": "RTX 4090", "management_mode": "managed", "project_id": 10}},
    )
    assert drift["has_drift"] is True
    assert drift["auto_remediated"] is False

    # Importing an observe-only machine blocks destructive destroy!
    tf.import_resource(
        stack_id=stack.stack_id,
        address="vm.observed_host",
        attributes={"management_mode": ManagementMode.OBSERVE_ONLY.value, "project_id": 10},
        holder_id="importer",
    )
    with pytest.raises(ObserveOnlyProtectionError):
        tf.destroy_stack(stack_id=stack.stack_id, project_id=10, holder_id="destroyer")


def test_inf05_ansible_bootstrap_idempotent_redacts_secrets_and_reports_step_errors(tmp_path: Path):
    """INF05: Bootstrap registers agent + collector, passes smoke test, is idempotent, and redacts secrets on errors."""
    store = SqliteInventoryStore(tmp_path / "infra.db")
    core = FakeCoreInventoryAdapter()
    infra = InfraInventoryService(store, core)
    runner = IdempotentAnsibleBootstrapper(infra)

    ssh_secret = "-----BEGIN OPENSSH PRIVATE KEY-----SECRET123"
    agent_secret = "xgpu-agent-tok-secret-999"

    req = BootstrapRequest(
        playbook_version="1.0.0",
        targets=(
            BootstrapHostTarget(
                external_uid="vm-01",
                name="gpu-vm-01",
                address="10.0.1.10",
                site="lab-1",
                project_id=5,
                has_nvidia_gpu=True,
            ),
            BootstrapHostTarget(
                external_uid="vm-bad-ssh",
                name="bad-ssh-vm",
                address="10.0.1.11",
                site="lab-1",
                project_id=5,
                ssh_reachable=False,
            ),
            BootstrapHostTarget(
                external_uid="vm-bad-gpu",
                name="bad-gpu-vm",
                address="10.0.1.12",
                site="lab-1",
                project_id=5,
                has_nvidia_gpu=True,
                gpu_runtime_ok=False,
            ),
        ),
        otlp_gateway_endpoint="https://otlp.xgpu.internal:4318",
        ssh_key_secret=ssh_secret,
        agent_token_secret=agent_secret,
    )

    res1 = runner.run_bootstrap(req)
    assert res1[0].status == "SUCCEEDED"
    assert res1[0].smoke_job_passed is True
    assert res1[0].installed_services == ("xgpu-agent.service", "xgpu-otel-collector.service")
    assert res1[1].status == "FAILED" and res1[1].failed_step == "preflight_ssh"
    assert res1[2].status == "FAILED" and res1[2].failed_step == "verify_gpu_runtime"

    # Zero secrets leaked in ANY step log!
    for host_res in res1:
        for step in host_res.steps:
            assert ssh_secret not in step["detail"]
            assert agent_secret not in step["detail"]

    # Repeating playbook is strictly idempotent (no duplicate services or servers)
    res2 = runner.run_bootstrap(req)
    assert res2[0].installed_services == ("xgpu-agent.service", "xgpu-otel-collector.service")
    assert len(infra.list_machines(site="lab-1")) == 1


def test_c01_cloud_provider_idempotent_provision_and_orphan_vm_reconciliation(tmp_path: Path):
    """C01: Idempotent create/bootstrap registers node; interrupted creation leaves zero orphan paid VMs after reconcile."""
    store = SqliteInventoryStore(tmp_path / "cloud.db")
    core = FakeCoreInventoryAdapter()
    infra = InfraInventoryService(store, core)
    bootstrapper = IdempotentAnsibleBootstrapper(infra)
    adapter = SingleCloudProviderAdapter("hetzner-gpu")
    cloud = CloudLifecycleService(adapter, bootstrapper)

    cloud.register_account(
        CloudAccount(
            account_id="acct-lab",
            provider="hetzner-gpu",
            project_id=7,
            region="eu-central",
            credential_secret_ref="hetzner-api-token",
        )
    )

    # Idempotent provision + bootstrap
    r1 = cloud.provision_and_bootstrap(
        account_id="acct-lab",
        sku_id="gpu-rtx4090-1x",
        site="eu-central-1",
        idempotency_key="job-42-vm",
        otlp_gateway_endpoint="https://otlp.xgpu.internal:4318",
        ssh_key_secret="ssh-sec",
        agent_token_secret="tok-sec",
    )
    r2 = cloud.provision_and_bootstrap(
        account_id="acct-lab",
        sku_id="gpu-rtx4090-1x",
        site="eu-central-1",
        idempotency_key="job-42-vm",
        otlp_gateway_endpoint="https://otlp.xgpu.internal:4318",
        ssh_key_secret="ssh-sec",
        agent_token_secret="tok-sec",
    )
    assert r1["created"] is True
    assert r2["created"] is False
    assert r1["instance"]["instance_id"] == r2["instance"]["instance_id"]
    assert r1["instance"]["registered_in_xgpu"] is True

    # Start / stop lifecycle works cleanly
    inst_id = r1["instance"]["instance_id"]
    assert adapter.stop_instance(inst_id).state == InstanceState.STOPPED
    assert adapter.start_instance(inst_id).state == InstanceState.RUNNING

    # Interrupted provisioning leaves an unregistered paid VM -> reconcile_orphans cleans it up!
    with pytest.raises(RuntimeError, match="Simulated crash"):
        cloud.provision_and_bootstrap(
            account_id="acct-lab",
            sku_id="gpu-l4-1x",
            site="eu-central-1",
            idempotency_key="job-99-crashed",
            otlp_gateway_endpoint="https://otlp.xgpu.internal:4318",
            ssh_key_secret="ssh-sec",
            agent_token_secret="tok-sec",
            simulate_bootstrap_interrupt=True,
        )
    assert len(adapter.list_live_instances()) == 2

    reconcile = cloud.reconcile_orphans(account_id="acct-lab")
    assert len(reconcile["terminated_orphans"]) == 1
    assert reconcile["healthy_instances"] == [inst_id]
    assert len(adapter.list_live_instances()) == 1
