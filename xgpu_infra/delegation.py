"""Receiver-side verification of XGPU Core delegation tokens (PLG03, ADR A04).

Wire-compatible with ``xgpu.plugins.delegation`` in ``TBS093A/xgpu-backend``:
- Token format: ``xgpu_dlg_v1.<base64url(json)>.<base64url(hmac_sha256)>``
- Signing key: ``sha256("xgpu-plugin-delegation-v1:" + secret)``
- Enforces issuer (``xgpu-core``), audience (``expected_audience``), expiry,
  project isolation (``project_id``), and required scopes.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import time
from collections.abc import Iterable
from dataclasses import dataclass

TOKEN_PREFIX = "xgpu_dlg_v1."
logger = logging.getLogger(__name__)


class DelegationAuthError(PermissionError):
    """Raised when a delegation token is missing, invalid, expired, or unauthorized."""

    def __init__(self, message: str, *, status_code: int = 403) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class DelegationClaims:
    iss: str
    aud: str
    actor_type: str
    actor_id: str
    caller_plugin_id: str | None
    project_id: int | None
    scopes: tuple[str, ...]
    correlation_id: str
    iat: int
    exp: int

    def has_scopes(self, required: Iterable[str]) -> bool:
        granted = set(self.scopes)
        if "*" in granted:
            return True
        for scope in required:
            if scope in granted:
                continue
            ns, _, _ = scope.partition(":")
            if f"{ns}:*" in granted:
                continue
            return False
        return True


def _signing_key(secret: str) -> bytes:
    return hashlib.sha256(f"xgpu-plugin-delegation-v1:{secret}".encode()).digest()


def _b64u_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64u_decode(data: str) -> bytes:
    pad = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + pad)


def verify_delegation_token(
    token: str,
    *,
    secret: str,
    expected_audience: str,
    expected_project_id: int | None = None,
    required_scopes: Iterable[str] = (),
    now_ts: int | None = None,
) -> DelegationClaims:
    """Verify HMAC-SHA256 signature, issuer, expiry, audience, project, and scopes."""
    if not token or not token.startswith(TOKEN_PREFIX):
        raise DelegationAuthError("Invalid delegation token prefix", status_code=401)
    rest = token[len(TOKEN_PREFIX) :]
    body, sep, sig = rest.partition(".")
    if not sep or not body or not sig:
        raise DelegationAuthError("Malformed delegation token", status_code=401)

    expected_sig = _b64u_encode(hmac.new(_signing_key(secret), body.encode("ascii"), hashlib.sha256).digest())
    if not hmac.compare_digest(sig, expected_sig):
        raise DelegationAuthError("Delegation token signature verification failed", status_code=401)

    try:
        raw = json.loads(_b64u_decode(body).decode("utf-8"))
    except Exception as exc:
        raise DelegationAuthError("Delegation token payload is not valid JSON", status_code=401) from exc

    now = int(time.time()) if now_ts is None else int(now_ts)
    if int(raw.get("exp", 0)) <= now:
        raise DelegationAuthError("Delegation token has expired", status_code=401)
    if raw.get("iss") != "xgpu-core":
        raise DelegationAuthError("Invalid delegation token issuer", status_code=401)
    if raw.get("aud") != expected_audience:
        raise DelegationAuthError(
            f"Delegation token audience mismatch: expected {expected_audience!r}", status_code=403
        )
    if expected_project_id is not None and raw.get("project_id") != expected_project_id:
        raise DelegationAuthError("Delegation token project mismatch", status_code=403)

    claims = DelegationClaims(
        iss=str(raw["iss"]),
        aud=str(raw["aud"]),
        actor_type=str(raw["actor_type"]),
        actor_id=str(raw["actor_id"]),
        caller_plugin_id=raw.get("caller_plugin_id"),
        project_id=raw.get("project_id"),
        scopes=tuple(str(s) for s in raw.get("scopes") or ()),
        correlation_id=str(raw.get("correlation_id") or ""),
        iat=int(raw["iat"]),
        exp=int(raw["exp"]),
    )
    req = tuple(required_scopes)
    if req and not claims.has_scopes(req):
        raise DelegationAuthError(f"Delegation token missing required scope(s): {', '.join(req)}", status_code=403)
    return claims


def extract_bearer_token(authorization: str | None) -> str | None:
    if not authorization:
        return None
    scheme, _, token = authorization.strip().partition(" ")
    if scheme.lower() != "bearer" or not token.strip():
        return None
    return token.strip()


def resolve_delegation_secret(explicit: str | None = None) -> str | None:
    val = explicit if explicit is not None else os.getenv("XGPU_DELEGATION_SECRET")
    if val is None or not val.strip():
        return None
    return val.strip()


INSECURE_DEV_MODE_ENV = "XGPU_PLUGIN_INSECURE_DEV_MODE"
_TRUTHY = {"1", "true", "yes", "on"}


def is_insecure_dev_mode() -> bool:
    """Unauthenticated calls are allowed only when explicitly opted into, and never in production."""
    flag = (os.getenv(INSECURE_DEV_MODE_ENV) or "").strip().lower() in _TRUTHY
    production = (os.getenv("XGPU_ENV") or "").strip().lower() in {"prod", "production"}
    return flag and not production


def is_delegation_secret_required() -> bool:
    """Fail closed by default: only the explicit insecure dev mode skips delegation verification."""
    return not is_insecure_dev_mode()


def require_delegation_secret_on_startup(explicit: str | None = None) -> str | None:
    """Refuse to start without XGPU_DELEGATION_SECRET unless the insecure dev mode is set explicitly."""
    secret = resolve_delegation_secret(explicit)
    if secret is None:
        if is_delegation_secret_required():
            raise RuntimeError(
                f"XGPU_DELEGATION_SECRET must be set (or {INSECURE_DEV_MODE_ENV}=true for local development only)"
            )
        logger.warning(
            "%s is on: plugin operations are NOT authenticated; never use this outside local development",
            INSECURE_DEV_MODE_ENV,
        )
    return secret

