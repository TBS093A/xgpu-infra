"""Multi-Cloud Offer Selector (C04), Spot Interruption Recovery (C03), and Managed K8s Ownership (INF08).

Design invariants:
- C04: ``OfferSelector`` evaluates compute + data-transfer cost, data residency / region allowlists,
  max hourly price, and live capacity; never picks solely the cheapest GPU hour or an out-of-policy
  region; automatically falls back to the next eligible offer when capacity is exhausted.
- C03: ``SpotInterruptionCoordinator`` reacts to a spot preemption notice by saving a checkpoint,
  ordering a compliant replacement (spot or on-demand fallback gated by data residency & budget cap),
  and resuming the workload from the saved checkpoint generation.
- INF08: ``MultiCloudProvisionerRegistry`` serves the same workload intent across multiple cloud
  providers with zero Core domain changes; ``ManagedK8sClusterManager`` handles managed clusters
  via Terraform (never Kubespray) with strict single-writer field ownership so Terraform never
  reverts live capacity changes performed by an active autoscaler.
"""

from __future__ import annotations

import enum
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from xgpu_infra.cloud import CloudAccount, ComputeProviderPort, ProviderInstance
from xgpu_infra.domain import ManagementMode

# ---------------------------------------------------------------------------
# C04 — OfferCatalog, CostPolicy, Locality & Fallback Selection
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ComputeOffer:
    offer_id: str
    provider: str
    region: str
    sku_id: str
    gpu_model: str
    gpu_count: int
    vram_mb: int
    on_demand_hourly_usd: float
    spot_hourly_usd: float | None = None
    available_capacity: int = 1
    startup_seconds: int = 60
    egress_usd_per_gb: float = 0.08


class OfferCatalogPort(Protocol):
    def list_offers(self) -> list[ComputeOffer]: ...


class InMemoryOfferCatalog:
    def __init__(self, offers: list[ComputeOffer] | None = None) -> None:
        self._offers: list[ComputeOffer] = list(offers or [])

    def add(self, offer: ComputeOffer) -> None:
        self._offers.append(offer)

    def list_offers(self) -> list[ComputeOffer]:
        return list(self._offers)


@dataclass(frozen=True)
class OfferSelectionPolicy:
    allowed_regions: tuple[str, ...]
    data_region: str
    allowed_providers: tuple[str, ...] = ()
    gpu_model: str | None = None
    min_gpu_count: int = 1
    max_hourly_price_usd: float | None = None
    dataset_size_gb: float = 0.0
    estimated_hours: float = 1.0
    prefer_spot: bool = False


@dataclass(frozen=True)
class RankedOffer:
    offer: ComputeOffer
    use_spot: bool
    hourly_price_usd: float
    compute_cost_usd: float
    transfer_cost_usd: float
    total_estimated_usd: float
    data_local: bool


@dataclass(frozen=True)
class OfferPlan:
    selected: RankedOffer
    fallbacks: tuple[RankedOffer, ...]
    rejected: tuple[dict[str, str], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "selected_offer_id": self.selected.offer.offer_id,
            "provider": self.selected.offer.provider,
            "region": self.selected.offer.region,
            "sku_id": self.selected.offer.sku_id,
            "use_spot": self.selected.use_spot,
            "hourly_price_usd": self.selected.hourly_price_usd,
            "compute_cost_usd": round(self.selected.compute_cost_usd, 4),
            "transfer_cost_usd": round(self.selected.transfer_cost_usd, 4),
            "total_estimated_usd": round(self.selected.total_estimated_usd, 4),
            "data_local": self.selected.data_local,
            "fallback_offer_ids": [f.offer.offer_id for f in self.fallbacks],
            "rejected": list(self.rejected),
        }


class NoEligibleOfferError(RuntimeError):
    """Raised when no offer satisfies region residency, budget, and capacity constraints."""


class OfferSelector:
    """Evaluates multi-cloud GPU offers by total cost (compute + transfer), locality & availability (C04)."""

    def __init__(self, catalog: OfferCatalogPort) -> None:
        self.catalog = catalog

    def select_plan(self, policy: OfferSelectionPolicy) -> OfferPlan:
        ranked: list[RankedOffer] = []
        rejected: list[dict[str, str]] = []

        for offer in self.catalog.list_offers():
            if offer.region not in policy.allowed_regions:
                rejected.append({"offer_id": offer.offer_id, "reason": "REGION_NOT_ALLOWED"})
                continue
            if policy.allowed_providers and offer.provider not in policy.allowed_providers:
                rejected.append({"offer_id": offer.offer_id, "reason": "PROVIDER_NOT_ALLOWED"})
                continue
            if policy.gpu_model and offer.gpu_model != policy.gpu_model:
                rejected.append({"offer_id": offer.offer_id, "reason": "GPU_MODEL_MISMATCH"})
                continue
            if offer.gpu_count < policy.min_gpu_count:
                rejected.append({"offer_id": offer.offer_id, "reason": "INSUFFICIENT_GPUS"})
                continue
            if offer.available_capacity <= 0:
                rejected.append({"offer_id": offer.offer_id, "reason": "NO_CAPACITY"})
                continue

            use_spot = bool(policy.prefer_spot and offer.spot_hourly_usd is not None)
            hourly = offer.spot_hourly_usd if use_spot and offer.spot_hourly_usd is not None else offer.on_demand_hourly_usd
            if policy.max_hourly_price_usd is not None and hourly > policy.max_hourly_price_usd:
                rejected.append({"offer_id": offer.offer_id, "reason": "OVER_MAX_HOURLY_PRICE"})
                continue

            data_local = offer.region == policy.data_region
            transfer_cost = 0.0 if data_local else max(0.0, policy.dataset_size_gb) * offer.egress_usd_per_gb
            compute_cost = hourly * max(0.01, policy.estimated_hours)
            total_cost = compute_cost + transfer_cost
            ranked.append(
                RankedOffer(
                    offer=offer,
                    use_spot=use_spot,
                    hourly_price_usd=hourly,
                    compute_cost_usd=compute_cost,
                    transfer_cost_usd=transfer_cost,
                    total_estimated_usd=total_cost,
                    data_local=data_local,
                )
            )

        if not ranked:
            raise NoEligibleOfferError(f"No eligible offers found; rejected={rejected}")

        # Sort by total estimated cost (compute + transfer), breaking ties by locality then startup time.
        ranked.sort(key=lambda r: (r.total_estimated_usd, not r.data_local, r.offer.startup_seconds))
        return OfferPlan(selected=ranked[0], fallbacks=tuple(ranked[1:]), rejected=tuple(rejected))


# ---------------------------------------------------------------------------
# C03 — Spot Policy & Interruption Recovery Coordinator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SpotPolicy:
    data_residency_regions: tuple[str, ...]
    max_hourly_price_usd: float
    allow_on_demand_fallback: bool = True
    checkpoint_grace_seconds: int = 120
    data_region: str = "eu-central"
    dataset_size_gb: float = 0.0
    estimated_hours: float = 2.0


@dataclass(frozen=True)
class SpotRecoveryResult:
    interrupted_instance_id: str
    checkpoint_id: str
    replacement_instance_id: str
    replacement_provider: str
    replacement_region: str
    used_on_demand_fallback: bool
    resumed: bool


class SpotFallbackBlockedError(PermissionError):
    """Raised when spot recovery cannot find a residency- & budget-compliant replacement."""


class SpotInterruptionCoordinator:
    """Handles spot preemption notices: checkpoint -> compliant replacement -> resume (C03)."""

    def __init__(
        self,
        *,
        selector: OfferSelector,
        registry: MultiCloudProvisionerRegistry,
    ) -> None:
        self.selector = selector
        self.registry = registry

    def handle_interruption(
        self,
        *,
        interrupted_instance_id: str,
        workload_id: str,
        accounts_by_provider: dict[str, CloudAccount],
        policy: SpotPolicy,
        save_checkpoint: Callable[[str, int], str],
        resume_from_checkpoint: Callable[[str, str], bool],
        gpu_model: str | None = None,
    ) -> SpotRecoveryResult:
        # 1. Trigger graceful checkpoint save within the spot preemption window
        checkpoint_id = save_checkpoint(workload_id, policy.checkpoint_grace_seconds)

        # 2. Try spot replacement first within strict data residency & price limits
        chosen: RankedOffer | None = None
        used_on_demand = False
        try:
            spot_plan = self.selector.select_plan(
                OfferSelectionPolicy(
                    allowed_regions=policy.data_residency_regions,
                    data_region=policy.data_region,
                    gpu_model=gpu_model,
                    max_hourly_price_usd=policy.max_hourly_price_usd,
                    dataset_size_gb=policy.dataset_size_gb,
                    estimated_hours=policy.estimated_hours,
                    prefer_spot=True,
                )
            )
            if spot_plan.selected.use_spot:
                chosen = spot_plan.selected
            elif policy.allow_on_demand_fallback:
                chosen = spot_plan.selected
                used_on_demand = True
        except NoEligibleOfferError as exc:
            if not policy.allow_on_demand_fallback:
                raise SpotFallbackBlockedError(
                    "No compliant spot replacement available and on-demand fallback is disabled"
                ) from exc

        if chosen is None:
            if not policy.allow_on_demand_fallback:
                raise SpotFallbackBlockedError(
                    "No spot replacement available and on-demand fallback is disabled"
                )
            try:
                od_plan = self.selector.select_plan(
                    OfferSelectionPolicy(
                        allowed_regions=policy.data_residency_regions,
                        data_region=policy.data_region,
                        gpu_model=gpu_model,
                        max_hourly_price_usd=policy.max_hourly_price_usd,
                        dataset_size_gb=policy.dataset_size_gb,
                        estimated_hours=policy.estimated_hours,
                        prefer_spot=False,
                    )
                )
                chosen = od_plan.selected
                used_on_demand = True
            except NoEligibleOfferError as exc:
                raise SpotFallbackBlockedError(
                    "On-demand fallback blocked by data residency or hourly budget limit"
                ) from exc

        # 3. Provision replacement on the chosen provider via MultiCloudProvisionerRegistry
        account = accounts_by_provider.get(chosen.offer.provider)
        if account is None:
            raise KeyError(f"No CloudAccount registered for provider {chosen.offer.provider!r}")
        inst, _created = self.registry.provision_intent(
            provider_name=chosen.offer.provider,
            account=account,
            sku_id=chosen.offer.sku_id,
            site=chosen.offer.region,
            idempotency_key=f"spot-replace:{workload_id}:{checkpoint_id}",
        )

        # 4. Resume workload from saved checkpoint on replacement instance
        resumed = bool(resume_from_checkpoint(inst.instance_id, checkpoint_id))
        return SpotRecoveryResult(
            interrupted_instance_id=interrupted_instance_id,
            checkpoint_id=checkpoint_id,
            replacement_instance_id=inst.instance_id,
            replacement_provider=chosen.offer.provider,
            replacement_region=chosen.offer.region,
            used_on_demand_fallback=used_on_demand,
            resumed=resumed,
        )


# ---------------------------------------------------------------------------
# INF08 — Multi-Cloud Provider Registry & Managed K8s Single-Writer Lifecycle
# ---------------------------------------------------------------------------


class MultiCloudProvisionerRegistry:
    """Dispatches identical provisioning intent across multiple ComputeProviderPort adapters (INF08)."""

    def __init__(self) -> None:
        self._providers: dict[str, ComputeProviderPort] = {}

    def register(self, provider_name: str, adapter: ComputeProviderPort) -> None:
        self._providers[provider_name] = adapter

    def providers(self) -> list[str]:
        return sorted(self._providers)

    def provision_intent(
        self,
        *,
        provider_name: str,
        account: CloudAccount,
        sku_id: str,
        site: str,
        idempotency_key: str,
    ) -> tuple[ProviderInstance, bool]:
        adapter = self._providers.get(provider_name)
        if adapter is None:
            raise KeyError(f"Unknown compute provider {provider_name!r}")
        return adapter.create_instance(
            account=account,
            sku_id=sku_id,
            site=site,
            idempotency_key=idempotency_key,
        )


class FieldOwner(enum.StrEnum):
    TERRAFORM = "terraform"
    AUTOSCALER = "autoscaler"


@dataclass
class ManagedNodePool:
    pool_name: str
    instance_type: str
    min_nodes: int
    max_nodes: int
    current_desired_nodes: int
    capacity_owner: FieldOwner = FieldOwner.AUTOSCALER


@dataclass
class ManagedK8sCluster:
    cluster_id: str
    provider: str  # e.g. "aws-eks" | "gcp-gke" | "azure-aks"
    region: str
    project_id: int
    management_mode: ManagementMode
    kubespray_used: bool = False  # INVARIANT: always False for managed clusters (INF08)
    node_pools: dict[str, ManagedNodePool] = field(default_factory=dict)
    connector_attached: bool = False
    terraform_ignore_changes: tuple[str, ...] = ("node_pools[*].current_desired_nodes",)


class ManagedK8sLifecycleError(RuntimeError):
    """Raised when an invalid lifecycle operation or ownership violation is attempted."""


class ManagedK8sClusterManager:
    """Separates import, Terraform-managed lifecycle, and destroy for managed K8s clusters (INF08)."""

    def __init__(self) -> None:
        self._clusters: dict[str, ManagedK8sCluster] = {}

    def import_cluster(
        self,
        *,
        cluster_id: str,
        provider: str,
        region: str,
        project_id: int,
        node_pools: list[ManagedNodePool],
    ) -> ManagedK8sCluster:
        """Import an existing managed cluster in observe-only mode (cannot be destroyed by plugin)."""
        cluster = ManagedK8sCluster(
            cluster_id=cluster_id,
            provider=provider,
            region=region,
            project_id=project_id,
            management_mode=ManagementMode.OBSERVE_ONLY,
            kubespray_used=False,
            node_pools={p.pool_name: p for p in node_pools},
            connector_attached=True,
        )
        self._clusters[cluster_id] = cluster
        return cluster

    def provision_managed_cluster(
        self,
        *,
        provider: str,
        region: str,
        project_id: int,
        node_pools: list[ManagedNodePool],
    ) -> ManagedK8sCluster:
        """Provision a Terraform-managed EKS/GKE/AKS cluster (never invokes Kubespray)."""
        cluster_id = f"mk8s-{provider}-{uuid.uuid4().hex[:8]}"
        cluster = ManagedK8sCluster(
            cluster_id=cluster_id,
            provider=provider,
            region=region,
            project_id=project_id,
            management_mode=ManagementMode.MANAGED,
            kubespray_used=False,
            node_pools={p.pool_name: p for p in node_pools},
            connector_attached=True,
        )
        self._clusters[cluster_id] = cluster
        return cluster

    def autoscaler_set_capacity(
        self,
        *,
        cluster_id: str,
        pool_name: str,
        desired_nodes: int,
    ) -> ManagedNodePool:
        """Autoscaler updates current_desired_nodes within Terraform-owned min/max bounds."""
        cluster = self._require(cluster_id)
        pool = cluster.node_pools[pool_name]
        if pool.capacity_owner != FieldOwner.AUTOSCALER:
            raise ManagedK8sLifecycleError(
                f"Pool {pool_name!r} capacity is owned by {pool.capacity_owner.value}, not autoscaler"
            )
        if not (pool.min_nodes <= desired_nodes <= pool.max_nodes):
            raise ValueError(
                f"desired_nodes={desired_nodes} outside Terraform-owned bounds [{pool.min_nodes}, {pool.max_nodes}]"
            )
        pool.current_desired_nodes = desired_nodes
        return pool

    def terraform_reconcile_pool(
        self,
        *,
        cluster_id: str,
        pool_name: str,
        instance_type: str,
        min_nodes: int,
        max_nodes: int,
        declared_desired_nodes: int,
    ) -> ManagedNodePool:
        """Apply Terraform spec changes WITHOUT reverting autoscaler-owned live capacity (INF08)."""
        cluster = self._require(cluster_id)
        if cluster.management_mode == ManagementMode.OBSERVE_ONLY:
            raise ManagedK8sLifecycleError("Cannot run Terraform apply on observe-only imported cluster")
        pool = cluster.node_pools[pool_name]
        pool.instance_type = instance_type
        pool.min_nodes = min_nodes
        pool.max_nodes = max_nodes
        if pool.capacity_owner == FieldOwner.AUTOSCALER:
            # Respect ignore_changes: keep autoscaler's live capacity, clamped only to new min/max bounds.
            pool.current_desired_nodes = max(min_nodes, min(max_nodes, pool.current_desired_nodes))
        else:
            pool.current_desired_nodes = max(min_nodes, min(max_nodes, declared_desired_nodes))
        return pool

    def destroy_cluster(self, cluster_id: str) -> dict[str, Any]:
        cluster = self._require(cluster_id)
        if cluster.management_mode != ManagementMode.MANAGED:
            raise ManagedK8sLifecycleError(
                f"Refusing to destroy cluster {cluster_id!r} in mode {cluster.management_mode.value}"
            )
        del self._clusters[cluster_id]
        return {"cluster_id": cluster_id, "destroyed": True}

    def _require(self, cluster_id: str) -> ManagedK8sCluster:
        if cluster_id not in self._clusters:
            raise KeyError(f"Unknown managed cluster {cluster_id!r}")
        return self._clusters[cluster_id]
