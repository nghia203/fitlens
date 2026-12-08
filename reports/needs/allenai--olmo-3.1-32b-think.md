# allenai/Olmo-3.1-32B-Think: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `97ade57a9cc55ed48bcd76be4b7a3b6fee61b80d`. Ngày 2026-12-08.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: engine does not support attention=hybrid for model_type=olmo3`

## Nguyên nhân và ghi chú

- `config.json` có `layer_types` trộn 48 layer `sliding_attention` và 16 layer `full_attention` (mẫu 3 sliding + 1 full, lặp lại), `sliding_window = 4096`, nên tool xếp `attention = hybrid`. `engine/supported.json` chưa có `olmo3` và chưa có golden case cho dạng hybrid này.
- Các trường khác đọc được đầy đủ: 64 layer, `num_key_value_heads = 8`, `head_dim = 128` (có trong config), `max_context = 65536`, `params_total = 32233522176` (khớp Hub API), có tham số theo layer.

## Cần làm

1. `/add-architecture olmo3` (hỗ trợ hybrid sliding/full), rồi chạy lại `uv run python3 tools/hf_fetch.py profile allenai/Olmo-3.1-32B-Think --write`.
