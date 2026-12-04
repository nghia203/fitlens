#!/usr/bin/env python3
"""Build ui/dist/data.json: the only data the UI sees. Drops candidate records and candidate fields.

relErr comes from reports/accuracy-latest.json (median memory error over verified cases);
if that is missing or null, falls back to the policy gate and labels it as unmeasured.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, iter_data_files, load_json, load_policy  # noqa: E402

SHOWN = {"provisional", "verified"}
OUT = ROOT / "ui" / "dist" / "data.json"


def visible_fields(fields: dict) -> dict:
    return {k: v for k, v in (fields or {}).items() if v.get("status") in SHOWN}


def rel_err() -> dict:
    latest = ROOT / "reports" / "accuracy-latest.json"
    if latest.exists():
        s = load_json(latest).get("summary") or {}
        if s.get("memory_median_error_pct") is not None:
            return {
                "value": s["memory_median_error_pct"] / 100,
                "label": f"sai số trung vị đo trên {s.get('memory_cases_verified')} ca golden verified",
                "source": "reports/accuracy-latest.json#summary.memory_median_error_pct",
            }
    gate = load_policy()["accuracy_gates"]["memory_case_abs_error_pct_max"]
    return {
        "value": gate / 100,
        "label": "sai số theo cổng, chưa đo",
        "source": "data/policy/freshness.yaml#accuracy_gates.memory_case_abs_error_pct_max",
    }


def build() -> dict:
    models = []
    for p in iter_data_files("models"):
        r = load_json(p)
        if r.get("status") not in SHOWN or not r.get("engine_supported"):
            continue
        models.append({"id": r["id"], "status": r["status"], "revision": r.get("revision"),
                       "attention": r["architecture"]["attention"], "fields": visible_fields(r.get("fields"))})
    hardware = []
    for p in iter_data_files("hardware"):
        r = load_json(p)
        f = visible_fields(r.get("fields"))
        if r.get("status") not in SHOWN or not (f.get("memory_gb") or {}).get("value"):
            continue
        hardware.append({"id": r["id"], "name": r.get("name", r["id"]), "status": r["status"], "fields": f})
    quants = []
    for p in iter_data_files("quant"):
        r = load_json(p)
        if r.get("status") not in SHOWN:
            continue
        for name, e in visible_fields(r.get("entries")).items():
            if e.get("value"):
                quants.append({"id": name, "format": r.get("format"), "measured_on": r.get("measured_on"), "entry": e})
    return {"relErr": rel_err(), "models": sorted(models, key=lambda m: m["id"]),
            "hardware": sorted(hardware, key=lambda h: h["id"]), "quants": quants}


if __name__ == "__main__":
    data = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False))
    print(f"{OUT.relative_to(ROOT)}: {len(data['models'])} models, {len(data['hardware'])} hardware, "
          f"{len(data['quants'])} quants, relErr={data['relErr']['value']} ({data['relErr']['label']})")
