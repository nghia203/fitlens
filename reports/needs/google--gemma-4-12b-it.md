# google/gemma-4-12B-it: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `43c9d014b231474fa7212dbb48a762566c2b255d`. Ngày 2026-12-09.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: engine does not support attention=hybrid for model_type=gemma4_unified_text`

## Ghi chú

- Repo thuộc nhóm `any-to-any` (nghia203 cho phép nhóm này trong policy ngày 2026-12-09, cùng đợt thêm Gemma 4 31B, 26B-A4B, E4B, E2B).
- Engine mới có golden case cho `gemma4_text`. `gemma4_unified_text` (48 layer, `global_head_dim` khác `head_dim`) chưa có golden case, nên hồ sơ để `candidate` và các trường cấu trúc cũng `candidate`.

## Cần làm

- `/add-architecture gemma4_unified_text`: đọc mã modeling và cách llama.cpp cấp KV cho kiến trúc này, viết golden `formula` trước, rồi sửa cả `engine/src` và `tools/refmodel.py`.
- Sau đó chạy lại `uv run python3 tools/hf_fetch.py profile google/gemma-4-12B-it --write`.
