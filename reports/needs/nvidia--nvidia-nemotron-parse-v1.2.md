# nvidia/NVIDIA-Nemotron-Parse-v1.2: blocker

Trạng thái hồ sơ: `candidate`. Ngày 2026-12-10.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: head_dim missing from config and not measurable from tensor shapes`
- `BLOCKER: max_position_embeddings missing`
- `BLOCKER: engine does not support attention=unknown for model_type=nemotron_parse`

## Cần làm

Model OCR/parse dạng encoder-decoder, không phải LLM chuẩn. Chạy `/add-architecture nemotron_parse` nếu muốn hỗ trợ.
