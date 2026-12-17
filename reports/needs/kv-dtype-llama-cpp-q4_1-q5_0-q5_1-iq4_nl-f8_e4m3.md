# Kiểu KV mới cần engine-engineer: llama.cpp b13413

`engine/supported.json` có kv_dtypes: f32, f16, bf16, fp8, q8_0, q4_0. llama.cpp b13413 cho `-ctk/-ctv` các kiểu: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1.

Thiếu trong engine: `q4_1`, `q5_0`, `q5_1`, `iq4_nl`, và `f8_e4m3` (có thể ánh xạ sang `fp8`, cần engine-engineer xác nhận).

Nguồn: https://github.com/ggml-org/llama.cpp/blob/b13413/tools/server/README.md (lấy 2026-12-17), "allowed values: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1".

Byte/phần tử cần lấy từ ggml (block size và type size) kèm golden case; không đoán ở đây.
