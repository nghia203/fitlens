---
name: verify-data
description: "Kiểm chứng độc lập một hoặc nhiều file dữ liệu (hoặc mọi file đã đổi): hồ sơ model bằng tools/verify_hf.py, nguồn web bằng subagent data-verifier, rồi chạy validator."
argument-hint: "[đường dẫn file | changed]"
allowed-tools: Agent Bash(uv run python3 tools/*) Bash(git diff *) Read Grep Glob
---

1. Xác định file cần kiểm:
   - `$ARGUMENTS` là đường dẫn → các file đó.
   - `changed` hoặc trống → `git diff --name-only origin/main...HEAD -- data/` cộng file chưa commit trong `data/`.
2. Bỏ qua `data/schema`, `data/policy`, và hồ sơ toàn `candidate`.
3. Kiểm chứng:
   - `data/models/*`: chạy `uv run python3 tools/verify_hf.py <các file>` (đọc lại config + header safetensors ở commit ghim, không dùng LLM). Chỉ khi script trả `partial` vì có trường nó không tính lại được, mới giao file đó cho `data-verifier`.
   - Các file còn lại (hardware, runtimes, quant, benchmarks): gom tất cả vào **một** subagent `data-verifier`, không mở một agent cho mỗi file.
4. Chạy `uv run python3 tools/validate_data.py <các file>`.
5. Trả về bảng: file | verdict | trường lệch | việc cần làm.
