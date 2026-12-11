# xgpu-plugin-infra

Out-of-process infrastructure integration plugin for **XGPU** (ADR A01, A05, A07; Stage E2 `INF01`).

## Responsibilities & Boundaries

- Owns `Site` / `Location` and `Machine` inventory in its own durable plugin store (`SqliteInventoryStore` by default for local-lab).
- Syncs discovered hosts into XGPU Core **exclusively** through the versioned Core API `POST /compute/v1/import-host` — never writes directly to Core PostgreSQL tables.
- Supports graduated `ManagementMode`:
  - `observe-only`: discovers & syncs host inventory/freshness without installing an agent, without taking ownership into Terraform, and strictly refuses `infra.destroy_machine` (`409 Conflict`).
  - `execution`: agent runs workloads while host lifecycle remains external.
  - `managed`: full infrastructure lifecycle managed by `xgpu-infra`.
- Exposes PLG01-compliant `plugin.manifest.json`, `GET /health`, `GET /manifest`, `POST /operations/execute`, and `POST /capabilities/{name}`.

## Delegation (fail-closed)

- `XGPU_DELEGATION_SECRET` is **required**: the plugin refuses to start without it. It must equal `XGPU_DELEGATION_SECRET` of XGPU Core (a key used only for delegation, never Core's `SECRET_KEY`).
- `XGPU_PLUGIN_INSECURE_DEV_MODE=true` skips token verification for local development only; it is ignored when `XGPU_ENV=production`.
