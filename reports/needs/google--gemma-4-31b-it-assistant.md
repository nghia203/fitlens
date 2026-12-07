# google/gemma-4-31B-it-assistant: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `627c5ec1458b9086b841a91e0512fd31fd2fbbf1`. Ngày 2026-12-07.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: engine does not support attention=hybrid for model_type=gemma4_text`

## Nguyên nhân và ghi chú

- Engine chưa hỗ trợ `gemma4_text`. Cần `/add-architecture gemma4_text`.
- Đây không phải model độc lập: repo là model "assistant" (drafter cho speculative decoding) của gemma-4-31B-it. Chỉ có 4 layer, 469518596 tham số BF16 (khớp Hub API). `text_config.num_kv_shared_layers = 4` cho thấy drafter dùng chung KV cache với model chính. Nếu tính như một model thường thì KV sẽ sai.
- Nhãn "Multimodal repo" trong note `params_total` do tool tự sinh có lẽ không đúng (repo không có `vision_config`). Đây là lỗi tool, chưa sửa dữ liệu.
- `text_config.global_head_dim = 512` (layer full) khác `head_dim = 256`, nhưng `hf_fetch.py` chưa đọc.

## Cần làm

1. Quyết định có liệt kê model assistant như một model riêng không, hay gắn vào model chính làm tuỳ chọn speculative decoding (cần thay đổi schema/engine).
2. `/add-architecture gemma4_text`, rồi chạy lại `profile --write`.
