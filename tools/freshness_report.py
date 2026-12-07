#!/usr/bin/env python3
"""Report how fresh the data is against the SLOs in data/policy/freshness.yaml.

  python3 tools/freshness_report.py                 # markdown summary
  python3 tools/freshness_report.py --json
  python3 tools/freshness_report.py --fail-on-breach   # exit 1 if any SLO is breached (weekly workflow)
  python3 tools/freshness_report.py --today 2027-06-01 # simulate a date
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import iter_data_files, load_json, load_policy, parse_duration, sourced_fields  # noqa: E402


def newest_date(field: dict) -> date | None:
    dates = [date.fromisoformat(s["retrieved_at"]) for s in field.get("sources", [])]
    return max(dates) if dates else None


def oldest_field_date(record: dict) -> date | None:
    dates = [d for _, f in sourced_fields(record) if (d := newest_date(f))]
    return min(dates) if dates else None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--fail-on-breach", action="store_true")
    ap.add_argument("--today")
    args = ap.parse_args()
    today = date.fromisoformat(args.today) if args.today else date.today()
    pol = load_policy()["datasets"]

    findings: list[dict] = []
    counts: dict[str, Counter] = {}

    def add(kind: str, dataset: str, rid: str, msg: str):
        findings.append({"kind": kind, "dataset": dataset, "id": rid, "message": msg})

    # Models: new models must reach provisional within the SLO; pinned revisions are re-checked weekly.
    m = pol["models"]
    vis = parse_duration(m["slo"]["new_popular_model_visible_within"])
    recheck = parse_duration(m["slo"]["revision_recheck_every"])
    counts["models"] = Counter()
    for p in iter_data_files("models"):
        r = load_json(p)
        counts["models"][r["status"]] += 1
        first = oldest_field_date(r)
        if r["status"] == "candidate" and first and today - first > vis:
            add("breach", "models", r["id"], f"candidate for {(today - first).days}d (SLO {m['slo']['new_popular_model_visible_within']})")
        newest = max((d for _, f in sourced_fields(r) if (d := newest_date(f))), default=None)
        if newest and today - newest >= recheck:
            add("due", "models", r["id"], f"revision not re-checked for {(today - newest).days}d")

    # Hardware: candidate fields must be resolved within the SLO; verified values re-verified periodically.
    h = pol["hardware"]
    new_vis = parse_duration(h["slo"]["new_product_visible_within"])
    reverify = parse_duration(h["slo"]["reverify_every"])
    counts["hardware"] = Counter()
    for p in iter_data_files("hardware"):
        r = load_json(p)
        counts["hardware"][r["status"]] += 1
        for name, f in sourced_fields(r):
            d = newest_date(f)
            if not d:
                continue
            if f["status"] == "candidate" and today - d > new_vis:
                add("breach", "hardware", r["id"], f"{name} still candidate after {(today - d).days}d")
            if f["status"] == "verified" and today - d > reverify:
                add("due", "hardware", r["id"], f"{name} verified {(today - d).days}d ago, re-verify every {h['slo']['reverify_every']}")

    # Runtimes, quant tables and benchmarks: stale if not touched for twice the check interval.
    for ds in ("runtimes", "quant_bpw", "benchmarks", "prices"):
        cfg = pol.get(ds)
        if not cfg:
            continue
        folder = cfg["path"].split("/", 1)[1]
        limit = parse_duration(cfg.get("stale_after") or cfg["check_every"]) * (1 if cfg.get("stale_after") else 2)
        counts[ds] = Counter()
        for p in iter_data_files(folder) if folder in ("runtimes", "quant", "benchmarks", "prices") else []:
            r = load_json(p)
            counts[ds][r.get("status", "?")] += 1
            newest = max((d for _, f in sourced_fields(r) if (d := newest_date(f))), default=None)
            newest = newest or max((date.fromisoformat(s["retrieved_at"]) for s in r.get("sources", [])), default=None)
            if newest and today - newest > limit:
                add("stale", ds, r["id"], f"last refreshed {(today - newest).days}d ago (limit {limit.days}d)")

    breaches = [f for f in findings if f["kind"] == "breach"]
    if args.json:
        print(json.dumps({"today": today.isoformat(), "counts": {k: dict(v) for k, v in counts.items()},
                          "findings": findings}, indent=2, ensure_ascii=False))
    else:
        print(f"# Độ tươi dữ liệu — {today.isoformat()}\n")
        print("| Bộ dữ liệu | candidate | provisional | verified |")
        print("| --- | --- | --- | --- |")
        for ds, c in counts.items():
            print(f"| {ds} | {c.get('candidate', 0)} | {c.get('provisional', 0)} | {c.get('verified', 0)} |")
        print()
        if not findings:
            print("Không có mục nào quá hạn.")
        for f in sorted(findings, key=lambda f: ("breach", "due", "stale").index(f["kind"])):
            print(f"- **{f['kind']}** `{f['dataset']}/{f['id']}`: {f['message']}")
    return 1 if (args.fail_on_breach and breaches) else 0


if __name__ == "__main__":
    sys.exit(main())
