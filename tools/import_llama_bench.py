"""Turn `llama-bench -o json` output into data/benchmarks records (status candidate, origin maintainer_run).

    uv run python3 tools/import_llama_bench.py reports/runs/<dir>/*.json --hardware-id <id>

Model and quant come from the GGUF file name (<Model>-<QUANT>.gguf); the model must exist in data/models.
The raw JSON must be committed under reports/runs/: each record's source points at it on GitHub.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DATA, ROOT  # noqa: E402

REPO_BLOB = "https://github.com/nghia203/fitlens/blob/main/"


GGUF_NAME = re.compile(r"(.+?)-((?:UD-)?(?:I?Q\d\w*|BF16|F16))\.gguf$")


def split_gguf_name(filename: str) -> tuple[str, str]:
    """'Qwen3.6-35B-A3B-UD-Q4_K_M.gguf' -> ('Qwen3.6-35B-A3B', 'UD-Q4_K_M')."""
    m = GGUF_NAME.fullmatch(Path(filename).name)
    if not m:
        raise ValueError(f"cannot read model/quant from {filename!r}")
    return m.group(1), m.group(2)


def build_record(rows: list[dict], hardware_id: str, model_ids: list[str], source_rel: str, today: str) -> dict:
    pp = next(r for r in rows if r["n_prompt"] and not r["n_gen"])
    tg = next(r for r in rows if r["n_gen"] and not r["n_prompt"])
    base, quant = split_gguf_name(pp["model_filename"])
    model_ref = next((i for i in model_ids if i.split("/")[-1] == base), None)
    if model_ref is None:
        raise ValueError(f"{base} has no record in data/models")
    slug = re.sub(r"[^a-z0-9]+", "-", base.lower())
    ngl = pp["n_gpu_layers"]
    excerpt = "\n".join(
        f"{r['cpu_info']} | {r['model_type']} | threads {r['n_threads']} | ngl {r['n_gpu_layers']} | "
        f"{'pp' + str(r['n_prompt']) if r['n_prompt'] else 'tg' + str(r['n_gen'])} | "
        f"{r['avg_ts']:.2f} ± {r['stddev_ts']:.2f} t/s | build {r['build_commit']} ({r['build_number']})"
        for r in (pp, tg))
    return {
        "id": f"{hardware_id}-{slug}-{quant.lower().replace('_', '-')}",
        "status": "candidate",
        "origin": "maintainer_run",
        "hardware_id": hardware_id,
        "model_ref": model_ref,
        "quant": quant,
        "runtime": {
            "name": "llama.cpp",
            "version": f"b{pp['build_number']} (commit {pp['build_commit']})",
            "flags": f"llama-bench -m {Path(pp['model_filename']).name} -p {pp['n_prompt']} -n {tg['n_gen']} -r {len(pp['samples_ts'])} -ngl {ngl}",
        },
        "settings": {"prompt_tokens": pp["n_prompt"], "gen_tokens": tg["n_gen"], "batch": 1, "gpu_layers": ngl},
        "metrics": {"prefill_tokens_per_s": round(pp["avg_ts"], 2), "decode_tokens_per_s": round(tg["avg_ts"], 2)},
        "sources": [{"url": REPO_BLOB + source_rel, "title": "llama-bench JSON (maintainer run)", "retrieved_at": today,
                     "excerpt": excerpt[:300]}],
        "log_excerpt": excerpt,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+", type=Path)
    ap.add_argument("--hardware-id", required=True)
    args = ap.parse_args()
    if not (DATA / "hardware" / f"{args.hardware_id}.json").exists():
        sys.exit(f"data/hardware/{args.hardware_id}.json chưa có: tạo hồ sơ phần cứng trước (/refresh-hardware)")
    today = date.today().isoformat()
    model_ids = [json.loads(p.read_text())["id"] for p in (DATA / "models").glob("*.json")]
    for f in args.files:
        rec = build_record(json.loads(f.read_text()), args.hardware_id, model_ids,
                           str(f.resolve().relative_to(ROOT)), today)
        out = DATA / "benchmarks" / f"{rec['id']}.json"
        out.write_text(json.dumps(rec, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(out.relative_to(ROOT))


if __name__ == "__main__":
    main()
