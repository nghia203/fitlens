#!/usr/bin/env python3
"""Decide whether a data change may be auto-merged or needs a human, per data/policy/freshness.yaml.

  python3 tools/diff_guard.py --base origin/main            # JSON decision on stdout
  python3 tools/diff_guard.py --base origin/main --github-output   # also write decision=... to $GITHUB_OUTPUT

Decision is "auto-merge-ok" only when every change is one that policy lets automation make:
new candidate/provisional records, provisional values moving by less than the threshold,
model promotions backed by a verification report, prices. Everything else -> "needs-human-review".
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, dataset_of, load_policy, sourced_fields  # noqa: E402

CODE_PREFIXES = ("engine/", "tools/", ".claude/", ".github/", "data/schema/", "data/policy/")


def git(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False)


def changed(base: str) -> list[tuple[str, str]]:
    out = git("diff", "--name-status", f"{base}...HEAD").stdout.splitlines()
    out += git("diff", "--name-status", "HEAD").stdout.splitlines()
    out += [f"A\t{p}" for p in git("ls-files", "--others", "--exclude-standard").stdout.splitlines()]
    seen: dict[str, str] = {}
    for line in out:
        parts = line.split("\t")
        if len(parts) >= 2:
            seen[parts[-1]] = parts[0][0]
    return sorted(seen.items())


def old_version(base: str, rel: str) -> dict | None:
    res = git("show", f"{base}:{rel}")
    return json.loads(res.stdout) if res.returncode == 0 else None


def has_verification(rel: str) -> bool:
    stem = rel.replace("data/", "").replace("/", "--").removesuffix(".json")
    report = ROOT / "reports" / "verification" / f"{stem}.json"
    if not report.exists():
        return False
    try:
        return json.loads(report.read_text(encoding="utf-8")).get("verdict") == "agree"
    except json.JSONDecodeError:
        return False


def pct_change(a, b) -> float | None:
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a:
        return abs(b - a) / abs(a) * 100
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="origin/main")
    ap.add_argument("--github-output", action="store_true")
    args = ap.parse_args()
    pol = load_policy()
    guards = pol["volume_guards"]

    reasons: list[str] = []
    stats = {"files": 0, "verified_values_changed": 0, "records_needing_verification": 0}
    files = changed(args.base)
    stats["files"] = len(files)
    if len(files) > guards["max_files_changed_auto"]:
        reasons.append(f"{len(files)} files changed > {guards['max_files_changed_auto']} (possible scraper failure)")

    for rel, op in files:
        if rel.startswith(CODE_PREFIXES):
            reasons.append(f"{rel}: code/schema/policy change")
            continue
        ds = dataset_of(ROOT / rel)
        if ds is None:
            # Run logs, open needs and verification reports are bot paperwork. Proposals and
            # the accuracy baseline are requests to change the truth -> human.
            if not rel.startswith(("reports/verification/", "reports/runs/", "reports/needs/")):
                reasons.append(f"{rel}: outside data/ (needs a human)")
            continue
        if op == "D":
            reasons.append(f"{rel}: record deleted (deprecate instead)")
            continue
        new = json.loads((ROOT / rel).read_text(encoding="utf-8"))
        old = old_version(args.base, rel)

        if ds == "golden":
            if new.get("status") == "verified" and (old is None or old.get("expected") != new.get("expected")
                                                    or old.get("status") != "verified"):
                reasons.append(f"{rel}: new or changed verified golden expectation")
            continue

        if ds == "benchmarks" and new.get("status") != "candidate" and (old is None or old.get("status") == "candidate"):
            reasons.append(f"{rel}: benchmark promoted beyond candidate")

        old_fields = dict(sourced_fields(old)) if old else {}
        new_fields = dict(sourced_fields(new))
        touched = False
        for name, nf in new_fields.items():
            of = old_fields.get(name)
            if of == nf:
                continue
            touched = True
            if of and of.get("status") == "verified":
                stats["verified_values_changed"] += 1
                reasons.append(f"{rel}: verified field {name} changed")
                continue
            if nf.get("status") == "verified":
                model_auto = ds == "models" and "human_approval" not in pol["datasets"]["models"]["promote_to_verified_when"]
                if not (model_auto and has_verification(rel)):
                    reasons.append(f"{rel}: {name} promoted to verified without allowed automation")
            if ds == "hardware" and nf.get("method") == "derived":
                reasons.append(f"{rel}: {name} uses a derived value (policy: derived_value_used)")
            change = pct_change(of.get("value") if of else None, nf.get("value"))
            if change is not None and change > guards["max_provisional_change_pct_auto"]:
                reasons.append(f"{rel}: {name} changed by {change:.1f}% (> {guards['max_provisional_change_pct_auto']}%)")
        for name in set(old_fields) - set(new_fields):
            reasons.append(f"{rel}: field {name} removed")
        if touched and new.get("status") != "candidate":
            stats["records_needing_verification"] += 1
            if not has_verification(rel):
                reasons.append(f"{rel}: no agreeing report in reports/verification/ from data-verifier")

    if stats["verified_values_changed"] > guards["max_verified_values_changed_auto"]:
        reasons.append(f"{stats['verified_values_changed']} verified value(s) changed")

    decision = "needs-human-review" if reasons else "auto-merge-ok"
    print(json.dumps({"decision": decision, "reasons": sorted(set(reasons)), "stats": stats}, indent=2, ensure_ascii=False))
    if args.github_output and os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as fh:
            fh.write(f"decision={decision}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
