#!/usr/bin/env python3
"""Build ui/dist/data.json: the only data the UI sees. Drops candidate records and candidate fields.

relErr: per part (weights / kv / recurrent), the policy percentile of |error| over verified memory golden cases
in reports/accuracy-latest.json; a part with no measured case falls back to the policy gate, labelled unmeasured.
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


PART_METRIC = {"weights": "weights_bytes", "kv": "kv_cache_bytes", "recurrent": "recurrent_state_bytes"}


def percentile(xs: list[float], p: float) -> float:
    """Nearest-rank percentile of a non-empty list."""
    xs = sorted(xs)
    return xs[max(0, -(-len(xs) * p // 100) - 1)]


def rel_err() -> dict:
    gates = load_policy()["accuracy_gates"]
    p = gates["ui_range_error_percentile"]
    errs: dict[str, list[float]] = {k: [] for k in PART_METRIC}
    latest = ROOT / "reports" / "accuracy-latest.json"
    for c in (load_json(latest).get("cases") or []) if latest.exists() else []:
        golden = ROOT / "data" / "golden" / f"{c['id']}.json"
        if c.get("kind") != "memory" or c.get("status") != "verified" or c.get("error_pct") is None or not golden.exists():
            continue
        metric = load_json(golden)["expected"]["metric"]
        part = next((k for k, m in PART_METRIC.items() if m == metric), None)
        if part:
            errs[part].append(abs(c["error_pct"]))
    gate = gates["memory_case_abs_error_pct_max"]
    value = {k: (percentile(v, p) if v else gate) / 100 for k, v in errs.items()}
    counts = ", ".join(f"{k} {len(v)}" if v else f"{k}: chưa đo, lấy cổng {gate}%" for k, v in errs.items())
    return {
        "value": value,
        "label": f"phân vị {p} của |sai số| các ca golden memory verified, theo từng phần ({counts})",
        "source": "reports/accuracy-latest.json#cases; data/policy/freshness.yaml#accuracy_gates.ui_range_error_percentile",
    }


def build() -> dict:
    models = []
    for p in iter_data_files("models"):
        r = load_json(p)
        if r.get("status") not in SHOWN or not r.get("engine_supported"):
            continue
        models.append({"id": r["id"], "status": r["status"], "revision": r.get("revision"),
                       "attention": r["architecture"]["attention"], "fields": visible_fields(r.get("fields")),
                       **({"warning": r["warning"]} if r.get("warning") else {})})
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
            "hardware": sorted(hardware, key=lambda h: h["id"]), "quants": quants, "vllm": vllm()}


def vllm_code_sources() -> list:
    """Sources of the vLLM code engine/src/concurrency.ts follows, from the formula-vllm-* golden cases (deduped by URL)."""
    out = {}
    for p in sorted((ROOT / "data" / "golden").glob("formula-vllm-*.json")):
        for s in load_json(p).get("sources") or []:
            if "github.com/vllm-project/vllm" in s["url"]:
                out.setdefault(s["url"], s)
    return list(out.values())


def vllm() -> dict | None:
    p = ROOT / "data" / "runtimes" / "vllm.json"
    r = load_json(p) if p.exists() else None
    if not r or r.get("status") not in SHOWN or not r.get("versions"):
        return None
    v = r["versions"][-1]
    return {"version": v["version"], "status": r["status"], "settings": visible_fields(v.get("settings")),
            "code_sources": vllm_code_sources()}


if __name__ == "__main__":
    data = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(data, ensure_ascii=False))
    print(f"{OUT.relative_to(ROOT)}: {len(data['models'])} models, {len(data['hardware'])} hardware, "
          f"{len(data['quants'])} quants, relErr={data['relErr']['value']} ({data['relErr']['label']})")
