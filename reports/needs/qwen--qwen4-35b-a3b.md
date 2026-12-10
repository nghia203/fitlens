# Qwen/Qwen4-35B-A3B: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `c93e56b88723044caa5fb44d752795e41f7a0cc8`. Ngày 2026-12-10.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: engine does not support attention=hybrid for model_type=qwen4_moe_text`

## Nguyên nhân

- `model_type = qwen4_moe_text` dùng attention kiểu hybrid, chưa có golden case `formula` nên engine chưa tính được KV cache cho kiến trúc này. Giá trị kiến trúc giữ nguyên như tool đọc, không sửa tay.

## Cần làm

- `/add-architecture qwen4_moe_text`: viết golden case `formula`, sửa `engine/src` và `tools/refmodel.py`, rồi profile lại.
