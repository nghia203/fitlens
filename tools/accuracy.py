#!/usr/bin/env python3
"""Run the golden accuracy suite and enforce the gates in data/policy/freshness.yaml.

  python3 tools/accuracy.py                       # full run, writes reports/accuracy-latest.json
  python3 tools/accuracy.py --kind formula -q     # fast check used by hooks
  python3 tools/accuracy.py --baseline reports/accuracy-baseline.json   # regression gate (CI)
  python3 tools/accuracy.py --write-baseline      # on main only
  python3 tools/accuracy.py --release             # also require roadmap gate 1 (>= 30 measured memory cases)

Only golden cases with status=verified are gated. Candidate/provisional cases are reported, never gated.
Each case is computed twice (tools/refmodel.py and the TypeScript engine) and the two must agree.
"""
from __future__ import annotations

import argparse
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import refmodel  # noqa: E402
from common import ROOT, iter_data_files, load_json, load_policy  # noqa: E402

REPORTS = ROOT / "reports"
TS_METRICS = {"kv_cache_bytes", "recurrent_state_bytes", "layer_kv_cache_bytes", "layer_recurrent_state_bytes", "device_kv_cache_bytes", "device_weights_bytes", "weights_bytes", "active_weights_bytes", "vllm_kv_pool_blocks", "vllm_users_served", "vllm_decode_tokens_per_s_per_user", "decode_tokens_per_s"}
GATE1_MIN_MEMORY_CASES = 30
# shortcut: llama.cpp's default -ub; measured logs and llama-bench runs are assumed to use it (none of the current
# measured cases has sliding layers, so it changes no number). Upgrade: record n_ubatch in each measured case.
LLAMA_DEFAULT_N_UBATCH = 512


def run_ts(jobs: list[dict]) -> dict:
    if not jobs:
        return {}
    proc = subprocess.run(
        ["node", str(ROOT / "engine" / "src" / "cli.ts")],
        input=json.dumps(jobs), capture_output=True, text=True, cwd=ROOT, check=False,
    )
    if proc.returncode != 0:
        return {j["id"]: {"error": f"node failed: {proc.stderr.strip()[:300]}"} for j in jobs}
    return json.loads(proc.stdout)


def _field_values(record: dict) -> dict:
    return {k: v.get("value") for k, v in (record.get("fields") or {}).items()}


def resolve_model(ref: str) -> dict:
    """Turn 'org/name' (optionally followed by notes) into a model dict from data/models."""
    from common import DATA, model_slug
    repo = ref.split()[0]
    path = DATA / "models" / f"{model_slug(repo)}.json"
    if not path.exists():
        raise refmodel.EngineError(f"no model profile for {repo}")
    rec = load_json(path)
    if rec["status"] == "candidate":
        raise refmodel.EngineError(f"model profile {repo} is still candidate")
    vals = _field_values(rec)
    vals["attention"] = rec["architecture"]["attention"]
    if not vals.get("params_total"):
        raise refmodel.EngineError(f"model profile {repo} has no params_total")
    return vals


def resolve_bandwidth(hardware_id: str) -> float:
    from common import DATA
    path = DATA / "hardware" / f"{hardware_id}.json"
    if not path.exists():
        raise refmodel.EngineError(f"no hardware profile {hardware_id}")
    bw = _field_values(load_json(path)).get("memory_bandwidth_gbs")
    if not bw:
        raise refmodel.EngineError(f"{hardware_id} has no memory_bandwidth_gbs")
    return float(bw)


def resolve_bpw(quant: str) -> float:
    for path in iter_data_files("quant"):
        entry = (load_json(path).get("entries") or {}).get(quant)
        if entry and entry.get("value"):
            return float(entry["value"])
    raise refmodel.EngineError(f"no bpw entry for quant {quant}")


def hardware_group(hardware_id: str) -> tuple[str, str]:
    """(vendor, kind): decode speed is fitted per group. Same kind, other vendor is another backend
    (CUDA vs ROCm, #15013 vs #15021) with another efficiency: ~70% vs ~55-62% of roofline for Q4_0."""
    from common import DATA
    path = DATA / "hardware" / f"{hardware_id}.json"
    if not path.exists():
        raise refmodel.EngineError(f"no hardware profile {hardware_id}")
    rec = load_json(path)
    return rec["vendor"], rec["kind"]


def same_build(a: dict, b: dict, within: int) -> bool:
    """Same runtime, and builds 'b<number> ...' at most `within` apart (else the version strings must match)."""
    if a["name"] != b["name"]:
        return False
    na, nb = (re.match(r"b(\d+)\b", r.get("version", "")) for r in (a, b))
    return abs(int(na[1]) - int(nb[1])) <= within if na and nb else a.get("version") == b.get("version")


def regressions(summary: dict, base: dict, max_pts: float) -> list[str]:
    """Memory and speed median errors may not grow by more than max_pts over the baseline (main)."""
    out = []
    for kind in ("memory", "speed"):
        now, was = summary.get(f"{kind}_median_error_pct"), base.get(f"{kind}_median_error_pct")
        if now is not None and was is not None and now - was > max_pts:
            out.append(f"{kind} median regressed {was:.2f}% -> {now:.2f}% (max +{max_pts} pts)")
    return out


def theil_sen(xs: list[float], ys: list[float]) -> tuple[float, float]:
    """Line y = a*x + b: a = median of pairwise slopes, b = median residual. One odd benchmark (CUDA #15013:
    RTX 2060 SUPER at 51% of roofline vs ~70% for the rest) swings least squares; the medians barely move."""
    slopes = [(ys[j] - ys[i]) / (xs[j] - xs[i]) for i in range(len(xs)) for j in range(i + 1, len(xs)) if xs[j] != xs[i]]
    a = statistics.median(slopes)
    return a, statistics.median(y - a * x for x, y in zip(xs, ys))


def decode_fit(runtime: dict, group: tuple[str, str], quant: str, policy: dict, exclude_id: str | None = None) -> dict | None:
    """Robust (Theil-Sen) fit of  seconds/token = a * roofline seconds + b_s  over benchmarks of one group.

    Grouped by (runtime, nearby builds, hardware vendor and kind, quant): one flat efficiency factor per chip does not
    hold (llama.cpp 8e672ef, Apple Q4_0: measured/roofline ~0.80 at 68 GB/s, ~0.40 at 800 GB/s), while a fixed
    per-token overhead on top of the roofline fits across chips. Newer builds are faster (Apple M5, c1d0e7a vs
    8e672ef: 10-36%), so only builds within pool_builds_within of each other are pooled.

    Returns None unless the policy's min_samples and min_distinct_bandwidths are met and a > 0, b_s >= 0.
    """
    rules = policy["datasets"]["benchmarks"]["use_in_decode_fit_when"]
    xs, ys, bandwidths = [], [], set()
    for b in (load_json(p) for p in iter_data_files("benchmarks")):
        if b["status"] == "candidate" or b["id"] == exclude_id or b["quant"] != quant:
            continue
        if not same_build(b["runtime"], runtime, rules["pool_builds_within"]):
            continue
        measured = b["metrics"].get("decode_tokens_per_s")
        if measured is None:
            continue
        try:
            if hardware_group(b["hardware_id"]) != group:
                continue
            model = resolve_model(b["model_ref"])
            bw = resolve_bandwidth(b["hardware_id"])
            ctx = (b.get("settings") or {}).get("gen_tokens", 0) // 2  # llama-bench tg starts from an empty cache
            read = (refmodel.weights_bytes(refmodel.active_params(model), resolve_bpw(b["quant"]))
                    + refmodel.kv_cache_bytes(model, ctx, 1, "f16", None, LLAMA_DEFAULT_N_UBATCH))
        except refmodel.EngineError:
            continue
        xs.append(read / (bw * 1e9))
        ys.append(1 / measured)
        bandwidths.add(bw)
    if len(xs) < rules["min_samples"] or len(bandwidths) < rules["min_distinct_bandwidths"]:
        return None
    a, b_s = theil_sen(xs, ys)
    return {"a": a, "b_s": b_s, "samples": len(xs), "bandwidth_gbs": [min(bandwidths), max(bandwidths)]} if a > 0 and b_s >= 0 else None


def decode_fit_leave_one_out(case: dict, policy: dict) -> dict | None:
    """decode_fit over the group of the case's own benchmark, without it: a speed case is never fitted to itself."""
    own_id = case["input"].get("benchmark_id")
    own = next((b for b in map(load_json, iter_data_files("benchmarks")) if b["id"] == own_id), None)
    if own is None:
        return None
    try:
        group = hardware_group(own["hardware_id"])
    except refmodel.EngineError:
        return None
    return decode_fit(own["runtime"], group, own["quant"], policy, exclude_id=own_id)


def resolve_case_input(case: dict, policy: dict) -> dict:
    """Fill model shape, bandwidth and bpw from data/ when the case references profiles."""
    inp = dict(case["input"])
    if case["kind"] in ("memory", "speed") and inp.get("runtime") == "llama-cpp":
        inp.setdefault("n_ubatch", LLAMA_DEFAULT_N_UBATCH)
    if "ref" in inp.get("model", {}):
        inp["model"] = resolve_model(inp["model"]["ref"])
    if case["expected"]["metric"].endswith("_per_s"):
        if "bandwidth_gbs" not in inp:
            inp["bandwidth_gbs"] = resolve_bandwidth(inp["hardware_id"])
    if case["expected"]["metric"] == "decode_tokens_per_s" and "decode_fit" not in inp:
        fit = decode_fit_leave_one_out(case, policy)
        if fit:
            inp["decode_fit"] = fit
    if "weight_bpw" not in inp and (case["expected"]["metric"].endswith("_per_s") or "weights" in case["expected"]["metric"]):
        inp["weight_bpw"] = resolve_bpw(inp["quant"])
    return inp


def pct_err(got: float, want: float) -> float:
    return abs(got - want) / abs(want) * 100 if want else float("inf")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kind", choices=["formula", "memory", "speed"])
    ap.add_argument("--baseline")
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--release", action="store_true")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args()

    policy = load_policy()
    gates = policy["accuracy_gates"]
    cases = [load_json(p) for p in iter_data_files("golden")]
    if args.kind:
        cases = [c for c in cases if c["kind"] == args.kind]

    # Resolve every case first so the TypeScript engine also sees cases that reference data/ profiles.
    resolved: dict[str, dict | Exception] = {}
    for c in cases:
        try:
            resolved[c["id"]] = resolve_case_input(c, policy)
        except (refmodel.EngineError, KeyError) as exc:
            resolved[c["id"]] = exc
    ts = run_ts([
        {"id": c["id"], "metric": c["expected"]["metric"], "input": resolved[c["id"]]}
        for c in cases
        if c["expected"]["metric"] in TS_METRICS and isinstance(resolved[c["id"]], dict)
    ])

    rows, failures = [], []
    for c in cases:
        metric, want = c["expected"]["metric"], c["expected"]["value"]
        row = {"id": c["id"], "kind": c["kind"], "status": c["status"], "expected": want}
        try:
            inp = resolved[c["id"]]
            if isinstance(inp, Exception):
                raise inp
            py = refmodel.evaluate(inp, metric)
            row["python"] = py
            row["error_pct"] = pct_err(py, want)
        except (refmodel.EngineError, KeyError) as exc:
            row["not_evaluable"] = str(exc)
        t = ts.get(c["id"])
        if isinstance(t, (int, float)):
            row["typescript"] = t
            if "python" in row:
                row["crosscheck_diff_pct"] = pct_err(t, row["python"])
        elif isinstance(t, dict):
            row["typescript_error"] = t.get("error")
        rows.append(row)

        if c["status"] != "verified":
            continue
        if "not_evaluable" in row:
            failures.append(f"{c['id']}: verified case not evaluable ({row['not_evaluable']})")
            continue
        if row["error_pct"] > c["tolerance_pct"] and c["kind"] == "formula":
            failures.append(f"{c['id']}: formula off by {row['error_pct']:.4f}% (tolerance {c['tolerance_pct']}%)")
        if c["kind"] == "memory" and row["error_pct"] > gates["memory_case_abs_error_pct_max"]:
            failures.append(f"{c['id']}: memory error {row['error_pct']:.1f}% > {gates['memory_case_abs_error_pct_max']}%")
        if row.get("crosscheck_diff_pct", 0) > gates["crosscheck_ts_vs_python_max_diff_pct"]:
            failures.append(f"{c['id']}: TypeScript and Python disagree by {row['crosscheck_diff_pct']:.4f}%")
        if "typescript_error" in row and c["expected"]["metric"] in TS_METRICS:
            failures.append(f"{c['id']}: TypeScript engine error: {row['typescript_error']}")

    def median_err(kind: str) -> float | None:
        errs = [r["error_pct"] for r in rows if r["kind"] == kind and r["status"] == "verified" and "error_pct" in r]
        return statistics.median(errs) if errs else None

    summary = {
        "memory_cases_verified": sum(1 for r in rows if r["kind"] == "memory" and r["status"] == "verified"),
        "speed_cases_verified": sum(1 for r in rows if r["kind"] == "speed" and r["status"] == "verified"),
        "memory_median_error_pct": median_err("memory"),
        "speed_median_error_pct": median_err("speed"),
        "not_gated": [r["id"] for r in rows if r["status"] != "verified"],
    }
    mm, sm = summary["memory_median_error_pct"], summary["speed_median_error_pct"]
    if mm is not None and mm > gates["memory_median_abs_error_pct_max"]:
        failures.append(f"memory median error {mm:.1f}% > {gates['memory_median_abs_error_pct_max']}%")
    if sm is not None and sm > gates["speed_median_abs_error_pct_max"]:
        failures.append(f"speed median error {sm:.1f}% > {gates['speed_median_abs_error_pct_max']}%")
    if args.baseline and Path(args.baseline).exists():
        failures += regressions(summary, load_json(Path(args.baseline)).get("summary", {}), gates["max_regression_pct_points"])
    if args.release and summary["memory_cases_verified"] < GATE1_MIN_MEMORY_CASES:
        failures.append(f"gate 1 needs >= {GATE1_MIN_MEMORY_CASES} verified measured memory cases, have {summary['memory_cases_verified']}")

    report = {"summary": summary, "cases": rows, "failures": failures}
    if not args.kind:
        REPORTS.mkdir(exist_ok=True)
        (REPORTS / "accuracy-latest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        if args.write_baseline:
            (REPORTS / "accuracy-baseline.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not args.quiet:
        failed = {f.split(":")[0] for f in failures}
        for r in rows:
            state = "skip " if r["status"] != "verified" else ("FAIL " if r["id"] in failed else "ok   ")
            err = f"{r['error_pct']:.4f}%" if "error_pct" in r else r.get("not_evaluable", "")
            print(f"{state}{r['kind']:<8}{r['id']:<44}{err}")
        print(json.dumps(summary, ensure_ascii=False))
        if summary["memory_cases_verified"] < GATE1_MIN_MEMORY_CASES:
            print(f"note: {summary['memory_cases_verified']}/{GATE1_MIN_MEMORY_CASES} measured memory cases for roadmap gate 1")
    for f in failures:
        print(f"GATE FAIL: {f}", file=sys.stderr)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
