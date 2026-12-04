#!/usr/bin/env python3
"""SessionStart hook: give Claude a short snapshot of data freshness at the start of every session.

Stdout of a SessionStart hook is added to Claude's context, so keep it under ~20 lines.
"""
import json
import os
import subprocess
import sys
from pathlib import Path

root = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
res = subprocess.run([sys.executable, "tools/freshness_report.py", "--json"], cwd=root, capture_output=True, text=True)
try:
    rep = json.loads(res.stdout)
except json.JSONDecodeError:
    print("FitLens: không đọc được báo cáo độ tươi dữ liệu (tools/freshness_report.py lỗi).")
    sys.exit(0)

counts = ", ".join(f"{ds}: " + "/".join(f"{k}={v}" for k, v in sorted(c.items())) for ds, c in rep["counts"].items() if c)
breaches = [f for f in rep["findings"] if f["kind"] == "breach"]
due = [f for f in rep["findings"] if f["kind"] != "breach"]
print(f"FitLens data snapshot ({rep['today']}): {counts}")
print(f"SLO breaches: {len(breaches)}; due/stale: {len(due)}")
for f in breaches[:5]:
    print(f"  - {f['dataset']}/{f['id']}: {f['message']}")
print("Nhắc: không sửa giá trị verified; mọi giá trị mới cần nguồn + ngày lấy; chạy data-verifier trước khi kết thúc.")
