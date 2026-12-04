#!/usr/bin/env python3
"""Stop hook: Claude may not end its turn while changed data or engine code fails the checks.

Runs only when data/ or engine/ files differ from HEAD (fast no-op otherwise).
Respects stop_hook_active so it never loops.
"""
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    event = json.load(sys.stdin)
    if event.get("stop_hook_active"):
        sys.exit(0)
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", event.get("cwd", "."))).resolve()
    diff = subprocess.run(["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True).stdout
    paths = [line[3:] for line in diff.splitlines()]
    data_changed = any(p.startswith("data/") for p in paths)
    code_changed = any(p.startswith("engine/") or p == "tools/refmodel.py" for p in paths)
    if not (data_changed or code_changed):
        sys.exit(0)

    problems = []
    if data_changed:
        r = subprocess.run([sys.executable, "tools/validate_data.py", "--changed", "--base", "HEAD"],
                           cwd=root, capture_output=True, text=True)
        if r.returncode:
            problems.append("validate_data:\n" + r.stdout[-2000:])
    r = subprocess.run([sys.executable, "tools/accuracy.py", "-q"], cwd=root, capture_output=True, text=True)
    if r.returncode:
        problems.append("accuracy gates:\n" + r.stderr[-2000:])
    if problems:
        print("Chưa được dừng: dữ liệu hoặc engine đang trượt cổng kiểm tra.\n\n" + "\n\n".join(problems), file=sys.stderr)
        sys.exit(2)
    sys.exit(0)


if __name__ == "__main__":
    main()
