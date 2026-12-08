# google/gemma-4-26B-A4B-it-assistant: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `6e5aaaf4c42b98394530b8fda2e95cadd65c151c`. Ngày 2026-12-07.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: engine does not support attention=hybrid for model_type=gemma4_text`

## Nguyên nhân và ghi chú

- (2026-12-08) Engine đã hỗ trợ `gemma4_text`, nhưng engine và `hf_fetch.py` cố ý từ chối model có `num_kv_shared_layers == num_hidden_layers`: KV nằm trong model chính, không tính như model độc lập. Profile lại vẫn sẽ ở `candidate`.
- Đây không phải model độc lập: repo là model "assistant" (drafter cho speculative decoding) của gemma-4-26B-A4B-it. Chỉ có 4 layer, 419711236 tham số BF16 (khớp Hub API). `text_config.num_kv_shared_layers = 4` cho thấy drafter dùng chung KV cache với model chính. Nếu tính như một model thường thì KV sẽ sai.
- Nhãn "Multimodal repo" trong note `params_total` do tool tự sinh có lẽ không đúng (repo không có `vision_config`). Đây là lỗi tool, chưa sửa dữ liệu.
- `hf_fetch.py` nay đã đọc `global_head_dim`.

## Cần làm

1. Quyết định có liệt kê model assistant như một model riêng không, hay gắn vào model chính làm tuỳ chọn speculative decoding (cần thay đổi schema/engine).
2. Nếu gắn vào model chính: cần thêm vào engine phần drafter (trọng số + không thêm KV).
- (2026-12-08) Hub hiện gắn `pipeline_tag = any-to-any` cho repo này, nên `hf_fetch.py profile` từ chối (ngoài phạm vi `text-generation` / `image-text-to-text`). Bản ghi cũ trong `data/models/` vẫn để nguyên.
