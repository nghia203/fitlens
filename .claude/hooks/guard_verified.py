#!/usr/bin/env python3
"""PreToolUse hook (Edit|Write): refuse edits that change a VERIFIED data value.

Automation may add data and update candidate/provisional values freely; verified values
change only through a human. A human running a session can set FITLENS_ALLOW_VERIFIED_EDIT=1.
Reads the hook event JSON on stdin; prints a deny decision as JSON on stdout.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

PROTECTED = ("data/hardware/", "data/models/", "data/runtimes/", "data/quant/", "data/golden/", "data/benchmarks/")


def deny(reason: str) -> None:
    print(json.dumps({"hookSpecificOutput": {
        "hookEventName": "PreToolUse",
        "permissionDecision": "deny",
        "permissionDecisionReason": reason,
    }}, ensure_ascii=False))
    sys.exit(0)


def verified_values(doc: dict) -> dict:
    out = {}
    for key in ("fields", "entries"):
        for name, f in (doc.get(key) or {}).items():
            if isinstance(f, dict) and f.get("status") == "verified":
                out[name] = (f.get("value"), f.get("unit"))
    for ver in doc.get("versions") or []:
        for name, f in (ver.get("settings") or {}).items():
            if f.get("status") == "verified":
                out[f"{ver.get('version')}:{name}"] = (f.get("value"), f.get("unit"))
    if doc.get("kind") and doc.get("status") == "verified":  # golden case
        out["expected"] = json.dumps(doc.get("expected"), sort_keys=True)
    return out


def committed_doc(root: Path, rel: str) -> dict:
    """The file as of HEAD: what a broken or deleted working copy used to hold."""
    res = subprocess.run(["git", "show", f"HEAD:{rel}"], cwd=root, capture_output=True, text=True, check=False)
    try:
        return json.loads(res.stdout) if res.returncode == 0 else {}
    except json.JSONDecodeError:
        return {}


def main() -> None:
    event = json.load(sys.stdin)
    if os.environ.get("FITLENS_ALLOW_VERIFIED_EDIT") == "1":
        sys.exit(0)
    tool = event.get("tool_name")
    ti = event.get("tool_input") or {}
    path = Path(ti.get("file_path", ""))
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", event.get("cwd", ".")))
    try:
        rel = path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        sys.exit(0)
    if not rel.startswith(PROTECTED) or not rel.endswith(".json"):
        sys.exit(0)

    old_text = path.read_text(encoding="utf-8") if path.exists() else ""
    if tool == "Write":
        new_text = ti.get("content", "")
    elif tool == "Edit":
        old_s, new_s = ti.get("old_string", ""), ti.get("new_string", "")
        new_text = old_text.replace(old_s, new_s) if ti.get("replace_all") else old_text.replace(old_s, new_s, 1)
    else:
        sys.exit(0)
    # A broken or missing working copy must not hide verified values: fall back to HEAD.
    try:
        old_doc = json.loads(old_text)
    except json.JSONDecodeError:
        old_doc = committed_doc(root, rel)
    before = verified_values(old_doc)
    if not before:
        sys.exit(0)
    try:
        after = verified_values(json.loads(new_text))
    except json.JSONDecodeError:
        deny(f"{rel}: nội dung mới không phải JSON hợp lệ trong khi file có giá trị verified. Hãy ghi JSON hợp lệ và giữ nguyên các giá trị verified.")
    touched = [k for k, v in before.items() if after.get(k) != v]
    if touched:
        deny(
            f"{rel}: các giá trị verified {touched} chỉ được đổi qua người duyệt. "
            "Hãy để nguyên giá trị cũ, ghi đề xuất vào reports/proposals/<ngày>-<id>.md (giá trị mới, nguồn, lý do) "
            "và mở PR có nhãn needs-human-review."
        )
    sys.exit(0)


if __name__ == "__main__":
    main()
