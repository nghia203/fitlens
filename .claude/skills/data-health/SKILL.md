---
name: data-health
description: "Báo cáo tình trạng dữ liệu và độ chính xác của FitLens: cổng golden test, độ tươi theo SLO, quyết định diff guard. Dùng khi được hỏi \"dữ liệu thế nào\", \"test có xanh không\", hoặc trước khi mở PR."
allowed-tools: Agent Bash(uv run python3 tools/*) Bash(git *) Read
---

Giao cho subagent `accuracy-auditor` và trả lại bản tóm tắt của nó, không thêm bớt con số.

Nếu người dùng chỉ cần một con số nhanh, chạy trực tiếp lệnh tương ứng thay vì gọi subagent:

- Độ chính xác: `uv run python3 tools/accuracy.py`
- Độ tươi: `uv run python3 tools/freshness_report.py`
- Có được auto-merge không: `uv run python3 tools/diff_guard.py --base origin/main`
