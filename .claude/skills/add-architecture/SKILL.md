---
name: add-architecture
description: "Thêm hỗ trợ cho một kiến trúc hoặc kiểu attention/KV mới vào engine, kèm golden test, để các hồ sơ model đang kẹt ở candidate được mở khoá."
argument-hint: "<model_type | org/name | kv-dtype>"
disable-model-invocation: true
allowed-tools: Agent Bash(uv run python3 tools/*) Bash(npm test) Bash(npm run *) Read Write Edit Grep Glob WebFetch
---

Mục tiêu: `$ARGUMENTS` được engine hỗ trợ đúng, có bằng chứng.

1. Đọc `reports/needs/` và các hồ sơ `candidate` liên quan để biết chính xác thiếu gì.
2. Tìm nguồn gốc của công thức: paper của kiến trúc, mã modeling trong transformers, và cách llama.cpp/vLLM cấp phát KV cho kiến trúc đó. Ghi URL.
3. Giao cho subagent `engine-engineer`, kèm các nguồn ở bước 2. Yêu cầu nó theo đúng quy trình 6 bước của nó.
4. Sau khi xong, chạy lại `uv run python3 tools/hf_fetch.py profile <repo> --write` cho các model bị kẹt; kiểm bằng `uv run python3 tools/verify_hf.py <file>`.
5. Nếu có số đo thật (log llama.cpp `llama_kv_cache: size = ...` hoặc log vLLM) cho kiến trúc này, thêm một golden case kind `memory` ở trạng thái `provisional` và ghi trong PR rằng cần người duyệt nâng lên `verified`.
6. Chạy `/data-health` và đưa kết quả vào mô tả PR.
