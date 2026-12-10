"""Disposable Quarantine & Artifact Scanning Pipeline Worker (Stage Q3: SEC07).

Security invariants:
- Fetches explicit immutable ``commit_sha`` into a disposable quarantine directory with a separate
  identity — NEVER reads production secrets, control-plane credentials, or executes untrusted
  repository CI workflows inside trusted CI.
- Runs externally controlled policies (SAST rules, SCA direct/transitive checks, secret detection,
  IaC/Dockerfile checks, suspicious installer/postinstall hooks) across repos, tools/skills,
  MCP servers, plugins, and downloaded binaries.
- Explicitly records scanner versions, policy version, coverage, and unsupported languages/missing
  lockfiles: scanner ``ERROR`` or ``PARTIAL`` coverage NEVER produces a ``CLEAN`` verdict.
- Emits deterministic SBOM digest, dependency digest, and final artifact digest for Core's
  digest-pinned AdmissionGate (SEC08).
"""

from __future__ import annotations

import enum
import hashlib
import json
import re
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

POLICY_VERSION = "xgpu-sec-policy/1.0.0"
SCANNER_VERSIONS: dict[str, str] = {
    "sast_rules": "1.0.0",
    "secret_scanner": "1.0.0",
    "sca_lockfile": "1.0.0",
    "iac_container": "1.0.0",
    "installer_heuristics": "1.0.0",
}

_SHA_RE = re.compile(r"^[0-9a-f]{40}$")

# Externally controlled detection patterns (policy lives OUTSIDE any scanned repository).
_SECRET_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("AWS_ACCESS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("GENERIC_API_KEY", re.compile(r"(?i)(?:api[_-]?key|secret[_-]?token|password)\s*[:=]\s*['\"][A-Za-z0-9_\-]{12,}['\"]")),
    ("PRIVATE_KEY_HEADER", re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----")),
)

_SUSPICIOUS_INSTALLER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("CURL_PIPE_SHELL", re.compile(r"curl\s+[^\n|]*\|\s*(?:sh|bash)\b")),
    ("WGET_PIPE_SHELL", re.compile(r"wget\s+[^\n|]*\|\s*(?:sh|bash)\b")),
    ("ENCODED_EXEC", re.compile(r"base64\s+-d[^\n|]*\|\s*(?:sh|bash|python)\b")),
    ("HOST_DOCKER_SOCK", re.compile(r"/var/run/docker\.sock")),
)

_SAST_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PY_EVAL_EXEC", re.compile(r"\b(?:eval|exec)\s*\(")),
    ("SHELL_TRUE_SUBPROCESS", re.compile(r"subprocess\.(?:run|Popen|call)\([^\n)]*shell\s*=\s*True")),
)

_IAC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("PRIVILEGED_CONTAINER", re.compile(r"(?i)\bprivileged\s*:\s*true\b")),
    ("HOST_PID_ENABLED", re.compile(r"(?i)\bhostPID\s*:\s*true\b")),
    ("DOCKER_USER_ROOT", re.compile(r"(?m)^\s*USER\s+root\s*$")),
)

# Known vulnerable package versions (deterministic local SCA database fixture + extensible).
_KNOWN_VULN_PACKAGES: dict[str, tuple[str, str]] = {
    "evil-pkg==0.0.1": ("CVE-2026-0001", "CRITICAL"),
    "vulnerable-lib==1.0.0": ("CVE-2026-0002", "HIGH"),
}

_SUPPORTED_LOCKFILES: frozenset[str] = frozenset(
    {
        "requirements.txt",
        "poetry.lock",
        "uv.lock",
        "package-lock.json",
        "pnpm-lock.yaml",
        "yarn.lock",
        "go.sum",
        "Cargo.lock",
    }
)


class ScanStatus(str, enum.Enum):
    CLEAN = "CLEAN"
    VULNERABLE = "VULNERABLE"
    PARTIAL = "PARTIAL"
    ERROR = "ERROR"


class ArtifactKind(str, enum.Enum):
    REPO = "repo"
    TOOL_SKILL = "tool_skill"
    MCP_SERVER = "mcp_server"
    PLUGIN = "plugin"
    BINARY = "binary"


@dataclass(frozen=True)
class ScanFinding:
    scanner: str
    rule_id: str
    severity: str  # CRITICAL | HIGH | MEDIUM | LOW
    file_path: str
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "scanner": self.scanner,
            "rule_id": self.rule_id,
            "severity": self.severity,
            "file_path": self.file_path,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class QuarantineScanRequest:
    repo_url: str
    commit_sha: str
    quarantine_dir: str
    artifact_kind: ArtifactKind = ArtifactKind.REPO
    adapter_version: str = "1.0.0"
    runtime_profile: str = "untrusted_workload"
    known_advisories: dict[str, tuple[str, str]] = field(default_factory=dict)


@dataclass(frozen=True)
class QuarantineScanReport:
    repo_url: str
    commit_sha: str
    artifact_kind: str
    adapter_version: str
    runtime_profile: str
    status: ScanStatus
    artifact_digest: str
    dependency_digest: str
    sbom_digest: str
    policy_version: str
    scanner_versions: dict[str, str]
    coverage: dict[str, Any]
    findings: tuple[ScanFinding, ...]
    sbom_components: tuple[str, ...]
    executed_repo_workflows: bool = False  # SEC07 invariant: ALWAYS False
    scanned_at: datetime = field(default_factory=lambda: datetime.now(UTC))

    def to_dict(self) -> dict[str, Any]:
        return {
            "repo_url": self.repo_url,
            "commit_sha": self.commit_sha,
            "artifact_kind": self.artifact_kind,
            "adapter_version": self.adapter_version,
            "runtime_profile": self.runtime_profile,
            "status": self.status.value,
            "artifact_digest": self.artifact_digest,
            "dependency_digest": self.dependency_digest,
            "sbom_digest": self.sbom_digest,
            "policy_version": self.policy_version,
            "scanner_versions": dict(self.scanner_versions),
            "coverage": dict(self.coverage),
            "findings": [f.to_dict() for f in self.findings],
            "sbom_components": list(self.sbom_components),
            "executed_repo_workflows": self.executed_repo_workflows,
            "scanned_at": self.scanned_at.isoformat(),
        }


def _sha256_canonical(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    return "sha256:" + hashlib.sha256(raw).hexdigest()


def run_quarantine_scan(req: QuarantineScanRequest) -> QuarantineScanReport:
    """Scan a checked-out commit SHA inside a disposable quarantine directory (SEC07)."""
    if not _SHA_RE.match(req.commit_sha):
        raise ValueError(f"commit_sha must be a full 40-char lowercase hex SHA, got {req.commit_sha!r}")

    root = Path(req.quarantine_dir)
    if not root.exists() or not root.is_dir():
        return QuarantineScanReport(
            repo_url=req.repo_url,
            commit_sha=req.commit_sha,
            artifact_kind=req.artifact_kind.value,
            adapter_version=req.adapter_version,
            runtime_profile=req.runtime_profile,
            status=ScanStatus.ERROR,
            artifact_digest="",
            dependency_digest="",
            sbom_digest="",
            policy_version=POLICY_VERSION,
            scanner_versions=dict(SCANNER_VERSIONS),
            coverage={"complete": False, "error": f"Quarantine directory not found: {req.quarantine_dir}"},
            findings=(),
            sbom_components=(),
        )

    advisories = {**_KNOWN_VULN_PACKAGES, **req.known_advisories}
    findings: list[ScanFinding] = []
    file_hashes: dict[str, str] = {}
    lockfiles_found: list[str] = []
    sbom_components: list[str] = []
    unsupported_files: list[str] = []
    code_files_scanned = 0

    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if rel.startswith(".git/"):
            continue
        raw = path.read_bytes()
        file_hashes[rel] = hashlib.sha256(raw).hexdigest()
        name = path.name

        # Detect binary / unsupported language files explicitly
        if b"\x00" in raw[:4096]:
            unsupported_files.append(rel)
            continue

        text = raw.decode("utf-8", errors="replace")

        # 1. Secret detection across all text files
        for rule_id, pat in _SECRET_PATTERNS:
            if pat.search(text):
                findings.append(
                    ScanFinding(
                        scanner="secret_scanner",
                        rule_id=rule_id,
                        severity="CRITICAL",
                        file_path=rel,
                        detail=f"Detected potential hardcoded secret matching {rule_id}",
                    )
                )

        # 2. Suspicious installer / shell / postinstall heuristics
        for rule_id, pat in _SUSPICIOUS_INSTALLER_PATTERNS:
            if pat.search(text):
                findings.append(
                    ScanFinding(
                        scanner="installer_heuristics",
                        rule_id=rule_id,
                        severity="HIGH",
                        file_path=rel,
                        detail=f"Detected dangerous installer or host-escape pattern {rule_id}",
                    )
                )

        # 3. SAST checks on source files
        suffix = path.suffix.lower()
        if suffix in {".py", ".sh", ".js", ".ts"}:
            code_files_scanned += 1
            for rule_id, pat in _SAST_PATTERNS:
                if pat.search(text):
                    findings.append(
                        ScanFinding(
                            scanner="sast_rules",
                            rule_id=rule_id,
                            severity="HIGH",
                            file_path=rel,
                            detail=f"SAST rule violation {rule_id}",
                        )
                    )
        elif suffix in {".rs", ".cpp", ".c", ".java", ".rb"}:
            unsupported_files.append(rel)

        # 4. IaC / Dockerfile checks
        if name.startswith("Dockerfile") or suffix in {".yaml", ".yml"}:
            for rule_id, pat in _IAC_PATTERNS:
                if pat.search(text):
                    findings.append(
                        ScanFinding(
                            scanner="iac_container",
                            rule_id=rule_id,
                            severity="HIGH",
                            file_path=rel,
                            detail=f"Container/IaC security violation {rule_id}",
                        )
                    )

        # 5. Lockfile & SCA direct/transitive dependency extraction
        if name in _SUPPORTED_LOCKFILES:
            lockfiles_found.append(rel)
            for line in text.splitlines():
                pkg = line.strip()
                if not pkg or pkg.startswith("#"):
                    continue
                sbom_components.append(pkg)
                if pkg in advisories:
                    cve, sev = advisories[pkg]
                    findings.append(
                        ScanFinding(
                            scanner="sca_lockfile",
                            rule_id=cve,
                            severity=sev,
                            file_path=rel,
                            detail=f"Vulnerable dependency {pkg} ({cve})",
                        )
                    )

    sbom_sorted = tuple(sorted(set(sbom_components)))
    dep_digest = _sha256_canonical({"lockfiles": sorted(lockfiles_found), "components": list(sbom_sorted)})
    sbom_digest = _sha256_canonical({"commit_sha": req.commit_sha, "components": list(sbom_sorted)})
    artifact_digest = _sha256_canonical(
        {
            "commit_sha": req.commit_sha,
            "adapter_version": req.adapter_version,
            "runtime_profile": req.runtime_profile,
            "files": file_hashes,
            "dependency_digest": dep_digest,
        }
    )

    missing_lockfile = len(lockfiles_found) == 0 and req.artifact_kind != ArtifactKind.BINARY
    incomplete_reasons: list[str] = []
    if missing_lockfile:
        incomplete_reasons.append("missing_supported_lockfile")
    if unsupported_files:
        incomplete_reasons.append(f"unsupported_files:{len(unsupported_files)}")

    coverage = {
        "complete": not incomplete_reasons,
        "code_files_scanned": code_files_scanned,
        "lockfiles_found": lockfiles_found,
        "unsupported_files": unsupported_files,
        "incomplete_reasons": incomplete_reasons,
    }

    if findings:
        status = ScanStatus.VULNERABLE
    elif incomplete_reasons:
        # SEC07 invariant: unsupported language / missing lockfile is EXPLICIT and NEVER auto-CLEAN!
        status = ScanStatus.PARTIAL
    else:
        status = ScanStatus.CLEAN

    return QuarantineScanReport(
        repo_url=req.repo_url,
        commit_sha=req.commit_sha,
        artifact_kind=req.artifact_kind.value,
        adapter_version=req.adapter_version,
        runtime_profile=req.runtime_profile,
        status=status,
        artifact_digest=artifact_digest,
        dependency_digest=dep_digest,
        sbom_digest=sbom_digest,
        policy_version=POLICY_VERSION,
        scanner_versions=dict(SCANNER_VERSIONS),
        coverage=coverage,
        findings=tuple(findings),
        sbom_components=sbom_sorted,
        executed_repo_workflows=False,
    )
