---
name: verify-data
description: "Kiểm chứng độc lập một hoặc nhiều file dữ liệu (hoặc mọi file đã đổi) bằng subagent data-verifier, rồi chạy validator."
argument-hint: "[đường dẫn file | changed]"
allowed-tools: Agent Bash(uv run python3 tools/*) Bash(git diff *) Read Grep Glob
---

1. Xác định file cần kiểm:
   - `$ARGUMENTS` là đường dẫn → các file đó.
   - `changed` hoặc trống → `git diff --name-only origin/main...HEAD -- data/` cộng file chưa commit trong `data/`.
2. Bỏ qua `data/schema`, `data/policy`, và hồ sơ toàn `candidate`.
3. Giao mỗi file cho subagent `data-verifier` (chạy song song tối đa 4).
4. Chạy `uv run python3 tools/validate_data.py <các file>`.
5. Trả về bảng: file | verdict | trường lệch | việc cần làm.
