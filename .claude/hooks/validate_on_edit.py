#!/usr/bin/env python3
"""PostToolUse hook (Edit|Write): validate what was just written and tell Claude right away.

- data/**.json      -> tools/validate_data.py on that file
- engine/** or tools/refmodel.py -> fast formula golden suite (both implementations)
Exit 2 sends stderr back to Claude so it fixes the problem before moving on.
"""
import json
import os
import subprocess
import sys
from pathlib import Path


def main() -> None:
    event = json.load(sys.stdin)
    path = Path((event.get("tool_input") or {}).get("file_path", ""))
    root = Path(os.environ.get("CLAUDE_PROJECT_DIR", event.get("cwd", "."))).resolve()
    try:
        rel = path.resolve().relative_to(root).as_posix()
    except ValueError:
        sys.exit(0)

    if rel.startswith("data/") and rel.endswith(".json") and not rel.startswith("data/schema/"):
        cmd = [sys.executable, "tools/validate_data.py", rel]
    elif rel.startswith("engine/") or rel == "tools/refmodel.py":
        cmd = [sys.executable, "tools/accuracy.py", "--kind", "formula", "-q"]
    else:
        sys.exit(0)

    res = subprocess.run(cmd, cwd=root, capture_output=True, text=True, check=False)
    if res.returncode != 0:
        msg = (res.stdout + res.stderr).strip().splitlines()[-25:]
        print(f"Kiểm tra sau khi sửa {rel} thất bại:\n" + "\n".join(msg), file=sys.stderr)
        sys.exit(2)
    sys.exit(0)


if __name__ == "__main__":
    main()
