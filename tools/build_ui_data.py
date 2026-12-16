#!/usr/bin/env python3
"""Build web/static/data.json: the only data the app sees. Drops candidate records and candidate fields.

decodeFits: seconds/token = a * roofline seconds + b_s per (runtime build, hardware vendor and kind, quant), fitted on all
non-candidate benchmarks by tools/accuracy.py; speedRelErr: the policy percentile of |error| over verified speed cases.

relErr: per part (weights / kv / recurrent), the policy percentile of |error| over verified memory golden cases
in reports/accuracy-latest.json; a part with no measured case falls back to the policy gate, labelled unmeasured.

en: English for the Vietnamese text in the data (ui/src/data-en.json, Vietnamese text -> English, only what is used); the English
pages swap it in when data.json loads. Text with no entry stays Vietnamese there, and this script lists it.
"""
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, iter_data_files, load_json, load_policy  # noqa: E402

SHOWN = {"provisional", "verified"}
OUT = ROOT / "web" / "static" / "data.json"
EN = ROOT / "ui" / "src" / "data-en.json"
VIETNAMESE = re.compile("[àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ]", re.I)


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
    counts_en = ", ".join(f"{k} {len(v)}" if v else f"{k}: not measured, gate {gate}% used" for k, v in errs.items())
    return {
        "value": value,
        "label": f"phân vị {p} của |sai số| các ca golden memory verified, theo từng phần ({counts})",
        "label_en": f"percentile {p} of |error| over the verified golden memory cases, per part ({counts_en})",
        "source": "reports/accuracy-latest.json#cases; data/policy/freshness.yaml#accuracy_gates.ui_range_error_percentile",
    }


def speed_rel_err() -> dict | None:
    p = load_policy()["accuracy_gates"]["ui_range_error_percentile"]
    latest = ROOT / "reports" / "accuracy-latest.json"
    errs = [abs(c["error_pct"]) for c in (load_json(latest).get("cases") or []) if latest.exists()
            if c.get("kind") == "speed" and c.get("status") == "verified" and c.get("error_pct") is not None] if latest.exists() else []
    if not errs:
        return None
    return {"value": percentile(errs, p) / 100,
            "label": f"phân vị {p} của |sai số| {len(errs)} ca golden speed verified (leave-one-out)",
            "label_en": f"percentile {p} of |error| over {len(errs)} verified golden speed cases (leave-one-out)",
            "source": "reports/accuracy-latest.json#cases"}


def decode_fits() -> list:
    import accuracy
    policy = load_policy()
    out, meta = {}, {}
    for p in iter_data_files("benchmarks"):
        b = load_json(p)
        if b["status"] not in SHOWN or b["metrics"].get("decode_tokens_per_s") is None:
            continue
        try:
            vendor, kind = accuracy.hardware_group(b["hardware_id"])
        except accuracy.refmodel.EngineError:
            continue
        key = (b["runtime"]["name"], b["runtime"].get("version"), vendor, kind, b["quant"])
        m = meta.setdefault(key, {"models": set(), "settings": set(), "sources": {}, "status": set()})
        m["status"].add(b["status"])
        m["models"].add(b["model_ref"].split(" (")[0])
        st = b.get("settings") or {}
        m["settings"].add((st.get("batch"), st.get("gen_tokens")))
        m["sources"].update({s["url"]: s for s in b["sources"]})
        if key not in out:
            fit = accuracy.decode_fit(b["runtime"], (vendor, kind), b["quant"], policy)
            out[key] = fit and {"runtime": key[0], "version": key[1], "vendor": vendor, "hardware_kind": kind, "quant": b["quant"], **fit}
    merged, mmeta = {}, {}  # nearby builds pool into the same fit: one entry, every build listed
    for key, f in out.items():
        if not f:
            continue
        k = (f["runtime"], f["vendor"], f["hardware_kind"], f["quant"], f["a"], f["b_s"])
        merged.setdefault(k, {**{x: y for x, y in f.items() if x != "version"}, "versions": []})["versions"].append(f["version"])
        mm = mmeta.setdefault(k, {"models": set(), "settings": set(), "sources": {}, "status": set()})
        for x in ("models", "settings", "sources", "status"):
            mm[x].update(meta[key][x])
    for k, f in merged.items():
        f["versions"].sort()
        # What the fit was measured on, so the UI can say when it extrapolates (other model, batch > 1).
        f["models"] = sorted(mmeta[k]["models"])
        f["batches"] = sorted({b for b, _ in mmeta[k]["settings"] if b is not None})
        f["gen_tokens"] = sorted({g for _, g in mmeta[k]["settings"] if g is not None})
        f["sources"] = list(mmeta[k]["sources"].values())
        f["status"] = "verified" if mmeta[k]["status"] == {"verified"} else "provisional"
    return sorted(merged.values(), key=lambda f: (f["runtime"], f["versions"][0] or "", f["quant"]))


TRENDING_URL = "https://huggingface.co/api/models?sort=trendingScore&direction=-1&limit=1000"


def trending(ids: set[str]) -> list[str]:
    """Shown models in Hugging Face trending order: the UI opens on the first one. Fetched only when
    FITLENS_TRENDING=1 (the Pages build); a local build or a failed request leaves the list empty (hard-coded default)."""
    if os.environ.get("FITLENS_TRENDING") != "1":
        return []
    try:
        with urllib.request.urlopen(urllib.request.Request(TRENDING_URL, headers={"User-Agent": "fitlens-build"}), timeout=30) as r:
            listed = json.load(r)
    except (OSError, ValueError) as exc:
        print(f"trending: skipped ({exc})", file=sys.stderr)
        return []
    return [m["id"] for m in listed if m.get("id") in ids]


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
        hardware.append({"id": r["id"], "name": r.get("name", r["id"]), "vendor": r.get("vendor"), "kind": r.get("kind"), "status": r["status"], "fields": f})
    quants = []
    for p in iter_data_files("quant"):
        r = load_json(p)
        if r.get("status") not in SHOWN:
            continue
        for name, e in visible_fields(r.get("entries")).items():
            if e.get("value"):
                quants.append({"id": name, "format": r.get("format"), "measured_on": r.get("measured_on"), "entry": e})
    data = {"relErr": rel_err(), "models": sorted(models, key=lambda m: m["id"]),
            "hardware": sorted(hardware, key=lambda h: h["id"]), "quants": quants, "vllm": vllm(),
            "decodeFits": decode_fits(), "speedRelErr": speed_rel_err(), "trending": trending({m["id"] for m in models})}
    data["en"] = english(data)
    return data


def strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, (list, dict)):
        for x in (o.values() if isinstance(o, dict) else o):
            yield from strings(x)


def english(data: dict) -> dict:
    tr = json.loads(EN.read_text(encoding="utf-8"))
    for r in (data["relErr"], data["speedRelErr"]):  # labels built here: their English is built here too
        if r:
            tr[r["label"]] = r.pop("label_en")
    used = set(strings(data))
    names = {h["name"] for h in data["hardware"]}  # the app translates hardware names itself (shortHw)
    missing = sorted(s for s in used if VIETNAMESE.search(s) and s not in tr and s not in names)
    if missing:
        print(f"{EN.relative_to(ROOT)}: {len(missing)} Vietnamese text(s) without English, shown in Vietnamese on /en/:", file=sys.stderr)
        for s in missing:
            print(f"  {s}", file=sys.stderr)
    return {k: v for k, v in tr.items() if k in used}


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
          f"{len(data['quants'])} quants, relErr={data['relErr']['value']} ({data['relErr']['label']}), "
          f"trending={data['trending'][:3]}")
