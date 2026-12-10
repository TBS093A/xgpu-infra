"""Tests for Stage F1 P2: C04 Offer Selector, C03 Spot Recovery, and INF08 Multi-Cloud & Managed K8s."""

from __future__ import annotations

import pytest

from xgpu_infra.cloud import CloudAccount, SingleCloudProviderAdapter
from xgpu_infra.multicloud import (
    ComputeOffer,
    FieldOwner,
    InMemoryOfferCatalog,
    ManagedK8sClusterManager,
    ManagedK8sLifecycleError,
    ManagedNodePool,
    MultiCloudProvisionerRegistry,
    OfferSelectionPolicy,
    OfferSelector,
    SpotFallbackBlockedError,
    SpotInterruptionCoordinator,
    SpotPolicy,
)


def test_c04_offer_selector_considers_transfer_cost_locality_residency_and_fallback() -> None:
    catalog = InMemoryOfferCatalog(
        [
            # Cheapest hourly GPU, but OUTSIDE allowed EU regions -> MUST BE REJECTED
            ComputeOffer(
                offer_id="us-cheap",
                provider="aws-gpu",
                region="us-east-1",
                sku_id="gpu-rtx4090-1x",
                gpu_model="RTX 4090",
                gpu_count=1,
                vram_mb=24576,
                on_demand_hourly_usd=0.35,
                available_capacity=10,
                egress_usd_per_gb=0.09,
            ),
            # Cheap hourly in eu-west, but 500 GB dataset egress makes it MORE expensive overall
            ComputeOffer(
                offer_id="eu-west-remote-data",
                provider="aws-gpu",
                region="eu-west-1",
                sku_id="gpu-rtx4090-1x",
                gpu_model="RTX 4090",
                gpu_count=1,
                vram_mb=24576,
                on_demand_hourly_usd=0.55,
                available_capacity=5,
                egress_usd_per_gb=0.08,
            ),
            # Slightly higher hourly in eu-central, but data-local (0 transfer cost!) -> BEST TOTAL COST
            ComputeOffer(
                offer_id="eu-central-local",
                provider="hetzner-gpu",
                region="eu-central-1",
                sku_id="gpu-rtx4090-1x",
                gpu_model="RTX 4090",
                gpu_count=1,
                vram_mb=24576,
                on_demand_hourly_usd=0.65,
                available_capacity=0,  # out of capacity in first check!
                egress_usd_per_gb=0.08,
            ),
            # Second EU-central offer with live capacity -> selected via fallback!
            ComputeOffer(
                offer_id="eu-central-fallback",
                provider="hetzner-gpu",
                region="eu-central-1",
                sku_id="gpu-l4-1x",
                gpu_model="RTX 4090",
                gpu_count=1,
                vram_mb=24576,
                on_demand_hourly_usd=0.75,
                available_capacity=2,
                egress_usd_per_gb=0.08,
            ),
        ]
    )
    selector = OfferSelector(catalog)
    plan = selector.select_plan(
        OfferSelectionPolicy(
            allowed_regions=("eu-central-1", "eu-west-1"),
            data_region="eu-central-1",
            dataset_size_gb=500.0,
            estimated_hours=2.0,
        )
    )
    assert plan.selected.offer.offer_id == "eu-central-fallback"
    assert plan.selected.data_local is True
    assert plan.selected.transfer_cost_usd == 0.0
    assert plan.selected.compute_cost_usd == pytest.approx(1.50)
    # eu-west-remote-data is kept as fallback (compute $1.10 + transfer $40.00 = $41.10)
    assert [f.offer.offer_id for f in plan.fallbacks] == ["eu-west-remote-data"]
    rejected_map = {r["offer_id"]: r["reason"] for r in plan.rejected}
    assert rejected_map["us-cheap"] == "REGION_NOT_ALLOWED"
    assert rejected_map["eu-central-local"] == "NO_CAPACITY"


def test_c03_spot_interruption_saves_checkpoint_falls_back_within_residency_and_resumes() -> None:
    registry = MultiCloudProvisionerRegistry()
    registry.register("hetzner-gpu", SingleCloudProviderAdapter("hetzner-gpu"))
    registry.register("aws-gpu", SingleCloudProviderAdapter("aws-gpu"))

    catalog = InMemoryOfferCatalog(
        [
            # Spot capacity exhausted in EU
            ComputeOffer(
                offer_id="hetzner-spot-eu",
                provider="hetzner-gpu",
                region="eu-central-1",
                sku_id="gpu-rtx4090-1x",
                gpu_model="RTX 4090",
                gpu_count=1,
                vram_mb=24576,
                on_demand_hourly_usd=0.65,
                spot_hourly_usd=0.30,
                available_capacity=0,
            ),
            # Compliant on-demand fallback on second provider in EU
            ComputeOffer(
                offer_id="aws-od-eu",
                provider="aws-gpu",
                region="eu-central-1",
                sku_id="gpu-rtx4090-1x",
                gpu_model="RTX 4090",
                gpu_count=1,
                vram_mb=24576,
                on_demand_hourly_usd=0.80,
                spot_hourly_usd=None,
                available_capacity=3,
            ),
        ]
    )
    coordinator = SpotInterruptionCoordinator(selector=OfferSelector(catalog), registry=registry)
    accounts = {
        "hetzner-gpu": CloudAccount("acc-h", "hetzner-gpu", 10, "eu-central-1", "secret://h"),
        "aws-gpu": CloudAccount("acc-a", "aws-gpu", 10, "eu-central-1", "secret://a"),
    }

    saved: list[tuple[str, int]] = []
    resumed_calls: list[tuple[str, str]] = []

    def save_ckpt(wid: str, grace: int) -> str:
        saved.append((wid, grace))
        return "ckpt-gen-007"

    def resume_fn(inst_id: str, ckpt_id: str) -> bool:
        resumed_calls.append((inst_id, ckpt_id))
        return True

    # Budget too low ($0.50/h) -> fallback blocked!
    with pytest.raises(SpotFallbackBlockedError):
        coordinator.handle_interruption(
            interrupted_instance_id="hetzner-spot-1",
            workload_id="train-job-9",
            accounts_by_provider=accounts,
            policy=SpotPolicy(
                data_residency_regions=("eu-central-1",),
                max_hourly_price_usd=0.50,
                allow_on_demand_fallback=True,
            ),
            save_checkpoint=save_ckpt,
            resume_from_checkpoint=resume_fn,
        )

    # Budget allows on-demand fallback ($1.00/h) -> checkpoints, provisions aws-gpu replacement, resumes!
    res = coordinator.handle_interruption(
        interrupted_instance_id="hetzner-spot-1",
        workload_id="train-job-9",
        accounts_by_provider=accounts,
        policy=SpotPolicy(
            data_residency_regions=("eu-central-1",),
            max_hourly_price_usd=1.00,
            allow_on_demand_fallback=True,
        ),
        save_checkpoint=save_ckpt,
        resume_from_checkpoint=resume_fn,
    )
    assert res.checkpoint_id == "ckpt-gen-007"
    assert res.replacement_provider == "aws-gpu"
    assert res.replacement_region == "eu-central-1"
    assert res.used_on_demand_fallback is True
    assert res.resumed is True
    assert resumed_calls == [(res.replacement_instance_id, "ckpt-gen-007")]


def test_inf08_multicloud_same_intent_and_managed_k8s_single_writer_ownership() -> None:
    # 1. Same intent provisions seamlessly on two different cloud providers
    registry = MultiCloudProvisionerRegistry()
    registry.register("hetzner-gpu", SingleCloudProviderAdapter("hetzner-gpu"))
    registry.register("gcp-gpu", SingleCloudProviderAdapter("gcp-gpu"))
    i1, c1 = registry.provision_intent(
        provider_name="hetzner-gpu",
        account=CloudAccount("a1", "hetzner-gpu", 1, "eu-central", "sec://1"),
        sku_id="gpu-rtx4090-1x",
        site="eu-central",
        idempotency_key="intent-1",
    )
    i2, c2 = registry.provision_intent(
        provider_name="gcp-gpu",
        account=CloudAccount("a2", "gcp-gpu", 1, "europe-west4", "sec://2"),
        sku_id="gpu-rtx4090-1x",
        site="europe-west4",
        idempotency_key="intent-1",
    )
    assert c1 and c2
    assert i1.instance_id.startswith("hetzner-gpu-")
    assert i2.instance_id.startswith("gcp-gpu-")

    # 2. Managed K8s never uses Kubespray and Terraform never reverts autoscaler capacity
    mgr = ManagedK8sClusterManager()
    cluster = mgr.provision_managed_cluster(
        provider="gcp-gke",
        region="europe-west4",
        project_id=1,
        node_pools=[
            ManagedNodePool(
                pool_name="gpu-pool",
                instance_type="g2-standard-8",
                min_nodes=1,
                max_nodes=8,
                current_desired_nodes=2,
                capacity_owner=FieldOwner.AUTOSCALER,
            )
        ],
    )
    assert cluster.kubespray_used is False
    assert cluster.connector_attached is True

    # Autoscaler scales pool to 5 nodes
    mgr.autoscaler_set_capacity(cluster_id=cluster.cluster_id, pool_name="gpu-pool", desired_nodes=5)
    # Terraform reconciles spec (with stale declared_desired_nodes=2) -> MUST keep autoscaler's 5!
    pool = mgr.terraform_reconcile_pool(
        cluster_id=cluster.cluster_id,
        pool_name="gpu-pool",
        instance_type="g2-standard-12",
        min_nodes=1,
        max_nodes=10,
        declared_desired_nodes=2,
    )
    assert pool.instance_type == "g2-standard-12"
    assert pool.current_desired_nodes == 5

    # Observe-only imported managed cluster cannot be mutated or destroyed by Terraform
    imported = mgr.import_cluster(
        cluster_id="eks-existing-1",
        provider="aws-eks",
        region="eu-central-1",
        project_id=1,
        node_pools=[ManagedNodePool("p1", "g5.xlarge", 1, 4, 2)],
    )
    with pytest.raises(ManagedK8sLifecycleError):
        mgr.destroy_cluster(imported.cluster_id)
    assert mgr.destroy_cluster(cluster.cluster_id)["destroyed"] is True
