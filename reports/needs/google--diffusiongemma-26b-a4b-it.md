# google/diffusiongemma-26B-A4B-it: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `cd40195554d3cfcb56f34b9adfb66efc790ed5b6`. Ngày 2026-12-10.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: engine does not support attention=hybrid for model_type=diffusion_gemma_text`

## Nguyên nhân

- `model_type = diffusion_gemma_text` dùng attention kiểu hybrid, chưa có golden case `formula` nên engine chưa tính được KV cache cho kiến trúc này. Giá trị kiến trúc giữ nguyên như tool đọc, không sửa tay.

## Cần làm

- `/add-architecture diffusion_gemma_text`: viết golden case `formula`, sửa `engine/src` và `tools/refmodel.py`, rồi profile lại.
