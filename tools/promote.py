#!/usr/bin/env python3
"""Promote data fields to status=verified, enforcing data/policy/freshness.yaml.

  # models: automatic, after data-verifier agreed
  python3 tools/promote.py data/models/qwen--qwen3-32b.json --by data-verifier

  # hardware / runtimes / quant: a named human, and each field needs two independent sources
  python3 tools/promote.py data/hardware/nvidia-h100-sxm.json --human alice --fields memory_gb,memory_bandwidth_gbs
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, dataset_of, load_json, load_policy, sourced_fields, verification_agrees, verification_report  # noqa: E402


def independent_sources(field: dict) -> bool:
    if field.get("method") == "measured":
        return True
    # Compare sites, not hosts: www.apple.com and support.apple.com are one vendor.
    # shortcut: last two labels only, wrong for suffixes like .co.uk; upgrade if a source uses one.
    sites = {".".join((urlparse(s["url"]).hostname or "").split(".")[-2:]) for s in field.get("sources", [])}
    return len(sites) >= 2


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--by", help="automation identity (models only)")
    ap.add_argument("--human", help="GitHub handle of the approving person")
    ap.add_argument("--fields", help="comma-separated field names (default: all non-candidate)")
    args = ap.parse_args()

    path = Path(args.path).resolve()
    rel = path.relative_to(ROOT).as_posix()
    ds = dataset_of(path)
    pol = load_policy()["datasets"]
    record = load_json(path)
    if not verification_agrees(record, verification_report(rel)):
        print(f"refused: no verification report that agrees with the current values of {rel}", file=sys.stderr)
        return 1

    auto_ok = ds == "models" and "human_approval" not in pol["models"]["promote_to_verified_when"]
    if not auto_ok and not args.human:
        print(f"refused: {ds} needs --human <handle> (policy requires human approval)", file=sys.stderr)
        return 1
    if ds == "models" and record.get("revision") in (None, "pending"):
        print("refused: model revision is not pinned", file=sys.stderr)
        return 1

    wanted = set(args.fields.split(",")) if args.fields else None
    who = args.human or args.by or "automation"
    today = date.today().isoformat()
    promoted, skipped = [], []
    for name, f in sourced_fields(record):
        if wanted and name not in wanted:
            continue
        if f["status"] in ("candidate", "verified", "deprecated") or f.get("value") is None:
            continue
        if ds != "models" and not independent_sources(f):
            skipped.append(f"{name} (needs a second independent source or a measurement)")
            continue
        f.update(status="verified", verified_by=who, verified_at=today)
        promoted.append(name)

    fields = [f for _, f in sourced_fields(record)]
    if fields and all(f["status"] in ("verified", "deprecated") for f in fields):
        record["status"] = "verified"
    path.write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"promoted": promoted, "skipped": skipped, "record_status": record["status"]}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
