---
name: refresh-runtimes
description: "Đợt cập nhật runtime hai tuần một lần: ghi nhận bản phát hành mới của llama.cpp, vLLM, SGLang, Ollama, MLX và các thay đổi mặc định ảnh hưởng tới bộ nhớ."
disable-model-invocation: true
allowed-tools: Agent Bash(uv run python3 tools/*) Bash(git *) Bash(gh pr create *) Bash(gh pr view *) Bash(gh pr list *) Bash(date *) Read Write Edit Grep Glob WebFetch
---

1. Giao cho subagent `runtime-curator` toàn bộ danh sách `watch` trong `data/policy/freshness.yaml`.
2. Giao tất cả hồ sơ đã đổi cho **một** subagent `data-verifier` trong một lần gọi.
3. Nếu có mặc định thay đổi: chạy `uv run python3 tools/accuracy.py`; nêu trong báo cáo ca nào bị ảnh hưởng.
4. Cổng, báo cáo `reports/runs/<YYYY-MM-DD>-<HHMM>-runtimes.md`, PR nhánh `data/auto-runtimes-…` như `/refresh-models` bước 4–5.
