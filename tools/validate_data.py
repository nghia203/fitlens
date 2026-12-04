#!/usr/bin/env python3
"""Validate FitLens data files: JSON Schema + provenance + plausibility rules.

Usage:
  python3 tools/validate_data.py                 # every data file
  python3 tools/validate_data.py --changed       # files changed vs origin/main (+ uncommitted)
  python3 tools/validate_data.py data/hardware/nvidia-h100-sxm.json ...
  add --json for machine-readable output

Exit code 1 if any error. Warnings never fail the run.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlparse

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (  # noqa: E402
    DATA, DATASETS, ROOT, changed_files, dataset_of, iter_data_files,
    load_json, load_policy, model_slug, parse_date, sourced_fields,
)

SCHEMA_DIR = DATA / "schema"


def build_validators() -> dict[str, Draft202012Validator]:
    resources = []
    for path in SCHEMA_DIR.glob("*.schema.json"):
        schema = load_json(path)
        resources.append((path.name, Resource.from_contents(schema)))
        resources.append((schema["$id"], Resource.from_contents(schema)))
    registry = Registry().with_resources(resources)
    return {
        ds: Draft202012Validator(load_json(SCHEMA_DIR / name), registry=registry)
        for ds, name in DATASETS.items()
    }


def expected_stem(dataset: str, record: dict) -> str:
    return model_slug(record["id"]) if dataset == "models" else record["id"]


def check_record(dataset: str, path: Path, record: dict, policy: dict) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warns: list[str] = []
    today = date.today()
    blocked = set(policy["datasets"]["hardware"]["discovery"].get("blocked_sources", []))

    if "id" in record and path.stem != expected_stem(dataset, record):
        errors.append(f"file name must be {expected_stem(dataset, record)}.json")

    fields = list(sourced_fields(record))
    for name, f in fields:
        if f.get("value") is None and f.get("status") != "candidate":
            errors.append(f"{name}: value null is only allowed while status=candidate")
        for src in f.get("sources", []):
            host = urlparse(src["url"]).hostname or ""
            if any(host == b or host.endswith("." + b) for b in blocked):
                errors.append(f"{name}: source {host} is blocked by policy")
            try:
                if parse_date(src["retrieved_at"]) > today:
                    errors.append(f"{name}: retrieved_at is in the future")
            except ValueError:
                errors.append(f"{name}: bad retrieved_at")
        if f.get("method") == "derived" and f.get("status") == "verified":
            warns.append(f"{name}: derived value marked verified; make sure every input is verified")

    # Record status may not claim more than its fields support.
    if record.get("status") == "verified":
        weak = [n for n, f in fields if f.get("status") not in ("verified", "deprecated")]
        if weak:
            errors.append(f"record is verified but these fields are not: {', '.join(weak)}")

    ranges = (policy.get("plausibility") or {}).get(dataset, {})
    flat = {n: f.get("value") for n, f in fields}
    for name, (lo, hi) in ranges.items():
        v = flat.get(name)
        if isinstance(v, (int, float)) and not (lo <= v <= hi):
            errors.append(f"{name}={v} outside plausible range [{lo}, {hi}]")

    if dataset == "hardware":
        sparse, dense = flat.get("fp16_tflops_sparse"), flat.get("fp16_tflops_dense")
        if isinstance(sparse, (int, float)) and isinstance(dense, (int, float)) and dense > sparse:
            errors.append("fp16_tflops_dense cannot exceed fp16_tflops_sparse")
        if flat.get("memory_bandwidth_gbs") is None and record.get("status") != "candidate":
            warns.append("memory_bandwidth_gbs missing: speed views will be disabled (policy: missing_bandwidth -> human review)")

    if dataset == "models":
        attn = record.get("architecture", {}).get("attention")
        h, kv = flat.get("num_attention_heads"), flat.get("num_key_value_heads")
        if isinstance(h, int) and isinstance(kv, int) and kv:
            if h % kv:
                errors.append("num_attention_heads must be a multiple of num_key_value_heads")
            if attn == "mha" and kv != h:
                errors.append("attention=mha but num_key_value_heads != num_attention_heads")
            if attn == "gqa" and not (1 < kv < h):
                errors.append("attention=gqa needs 1 < num_key_value_heads < num_attention_heads")
            if attn == "mqa" and kv != 1:
                errors.append("attention=mqa needs num_key_value_heads == 1")
        if attn == "mla" and (flat.get("kv_lora_rank") is None or flat.get("qk_rope_head_dim") is None):
            errors.append("attention=mla needs kv_lora_rank and qk_rope_head_dim")
        hid, hd = flat.get("hidden_size"), flat.get("head_dim")
        if isinstance(hid, int) and isinstance(h, int) and isinstance(hd, int) and h * hd != hid:
            warns.append(f"num_attention_heads*head_dim={h * hd} != hidden_size={hid} (normal for some models; never infer head_dim)")
        if record.get("status") in ("provisional", "verified") and not record.get("engine_supported"):
            errors.append("engine_supported=false: record must stay candidate until the engine supports it")

    if dataset == "golden" and record.get("kind") in ("memory", "speed") and record.get("status") == "verified":
        if not record.get("sources"):
            errors.append("verified memory/speed golden case needs the measurement source")

    return errors, warns


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="*")
    ap.add_argument("--changed", action="store_true")
    ap.add_argument("--base", default="origin/main")
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    if args.paths:
        files = [Path(p).resolve() for p in args.paths]
    elif args.changed:
        files = [p for p in changed_files(args.base) if p.suffix == ".json" and dataset_of(p)]
    else:
        files = list(iter_data_files())

    validators = build_validators()
    policy = load_policy()
    results = []
    for path in files:
        ds = dataset_of(path)
        if not ds:
            continue
        rel = str(path.relative_to(ROOT))
        try:
            record = load_json(path)
        except json.JSONDecodeError as exc:
            results.append({"file": rel, "errors": [f"invalid JSON: {exc}"], "warnings": []})
            continue
        errors = [
            f"schema: {'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message}"
            for e in sorted(validators[ds].iter_errors(record), key=lambda e: list(e.absolute_path))
        ]
        if not errors:
            more, warns = check_record(ds, path, record, policy)
            errors += more
        else:
            warns = []
        results.append({"file": rel, "errors": errors, "warnings": warns})

    n_err = sum(len(r["errors"]) for r in results)
    if args.json:
        print(json.dumps({"files": results, "error_count": n_err}, ensure_ascii=False, indent=2))
    else:
        for r in results:
            for e in r["errors"]:
                print(f"ERROR {r['file']}: {e}")
            for w in r["warnings"]:
                print(f"warn  {r['file']}: {w}")
        print(f"{len(results)} file(s) checked, {n_err} error(s)")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
