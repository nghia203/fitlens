"""Shared helpers for FitLens data tools (stdlib + pyyaml + jsonschema)."""
from __future__ import annotations

import json
import re
import subprocess
from datetime import date, timedelta
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
POLICY_PATH = DATA / "policy" / "freshness.yaml"

# data sub-folder -> schema file
DATASETS = {
    "hardware": "hardware.schema.json",
    "models": "model.schema.json",
    "runtimes": "runtime.schema.json",
    "quant": "quant.schema.json",
    "golden": "golden.schema.json",
    "benchmarks": "benchmark.schema.json",
}

STATUS_RANK = {"candidate": 0, "provisional": 1, "verified": 2, "deprecated": -1}


def load_policy() -> dict:
    with POLICY_PATH.open(encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def parse_duration(text: str) -> timedelta:
    m = re.fullmatch(r"(\d+)([hd])", str(text).strip())
    if not m:
        raise ValueError(f"bad duration {text!r}; use e.g. 24h or 7d")
    n, unit = int(m.group(1)), m.group(2)
    return timedelta(hours=n) if unit == "h" else timedelta(days=n)


def parse_date(text: str) -> date:
    return date.fromisoformat(text)


def dataset_of(path: Path) -> str | None:
    try:
        rel = path.resolve().relative_to(DATA)
    except ValueError:
        return None
    return rel.parts[0] if rel.parts and rel.parts[0] in DATASETS else None


def iter_data_files(dataset: str | None = None):
    names = [dataset] if dataset else list(DATASETS)
    for name in names:
        folder = DATA / name
        if folder.is_dir():
            yield from sorted(folder.glob("*.json"))


def load_json(path: Path) -> dict:
    with path.open(encoding="utf-8") as fh:
        return json.load(fh)


def model_slug(repo_id: str) -> str:
    """'Qwen/Qwen3-32B' -> 'qwen--qwen3-32b' (file name stem)."""
    return repo_id.replace("/", "--").lower()


def sourced_fields(record: dict):
    """Yield (name, field_dict) for every sourced value in a record."""
    for key in ("fields", "entries"):
        for name, field in (record.get(key) or {}).items():
            if isinstance(field, dict) and "method" in field:
                yield name, field
    for ver in record.get("versions") or []:
        for name, field in (ver.get("settings") or {}).items():
            yield f"{ver.get('version')}:{name}", field


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=False).stdout


def changed_files(base: str = "origin/main") -> list[Path]:
    """Files changed vs base plus uncommitted and untracked files."""
    names = set()
    for out in (
        git("diff", "--name-only", f"{base}...HEAD"),
        git("diff", "--name-only", "HEAD"),
        git("ls-files", "--others", "--exclude-standard"),
    ):
        names.update(line.strip() for line in out.splitlines() if line.strip())
    return [ROOT / n for n in sorted(names) if (ROOT / n).exists()]
