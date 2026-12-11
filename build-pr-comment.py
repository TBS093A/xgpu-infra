#!/usr/bin/env python3
"""Builds the PR comment body (JSON on stdout) from gate-results.json, which ci-gate.py fills in
as each job runs. Shared across all XGPU repositories so pre-merge / post-merge / release gates
render a consistent summary table and sticky PR comment."""
import json
import os

GATES = [
    ("secrets", "Secret scan (gitleaks)"),
    ("ci-policy", "CI trust & SHA-pin policy"),
    ("lint", "Lint"),
    ("unit-tests", "Tests"),
    ("tests", "Build & bundle / smoke test"),
    ("ui-e2e", "UI tests (Playwright)"),
    ("semgrep", "SAST (Semgrep)"),
    ("iac", "IaC scan (Trivy config)"),
    ("sca-fs", "SCA dependencies (Trivy fs)"),
    ("sca-image", "Image scan (Trivy image)"),
]
DELIVERY = [
    ("promote", "Promote develop -> master"),
    ("push", "Publish artifacts / image"),
    ("tag", "Release tag & GitHub Release"),
    ("deploy", "Deploy"),
]
OPTIONAL = {"lint", "unit-tests", "tests", "ui-e2e", "semgrep", "iac", "sca-fs", "sca-image", "ci-policy", "push", "deploy"}

mode = os.environ.get("CI_MODE", "gate")
build_result = os.environ.get("BUILD_RESULT", "")
commit = os.environ.get("COMMIT_SHA", "")[:8]
build_number = os.environ.get("BUILD_NUMBER", "?")
build_url = os.environ.get("BUILD_URL", "")

try:
    results = json.load(open("gate-results.json", encoding="utf-8"))
except Exception:
    results = {}


def rows(checks):
    out = []
    for key, label in checks:
        gate = results.get(key)
        if gate is None and key in OPTIONAL:
            continue
        if gate is None:
            out.append(f"| {label} | ⏭️ _not run_ | |")
        else:
            icon = "✅ pass" if gate["passed"] else "❌ **FAIL**"
            out.append(f"| {label} | {icon} | {gate['detail']} |")
    return out


checks = DELIVERY if mode == "delivery" else GATES
failed = any(not results[k]["passed"] for k, _ in checks if k in results) or build_result in ("FAILURE", "ABORTED")
complete = bool(results) and all(k in results for k, _ in checks if k not in OPTIONAL)
what = "Release" if mode == "delivery" else "PRE-MERGE gate"
if failed:
    verdict = f"❌ {what} failed" + (" - do not merge" if mode == "gate" else "")
elif complete:
    verdict = "✅ Released" if mode == "delivery" else "✅ PRE-MERGE gate passed"
else:
    verdict = f"⚠️ {what} incomplete - see the run log"

lines = [f"### {verdict} for `{commit}`", ""]
if mode == "delivery":
    lines += ["| Step | Result | Details |", "|---|---|---|", *rows(DELIVERY)]
else:
    lines += ["| Check | Result | Details |", "|---|---|---|", *rows(GATES)]
lines += ["", f"[Run #{build_number}]({build_url})"]

print(json.dumps({"body": "\n".join(lines)}))
