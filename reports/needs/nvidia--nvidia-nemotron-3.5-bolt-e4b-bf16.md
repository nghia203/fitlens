# nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `45cdd367821cb229f1484dfa665954f738f710dc`. Ngày 2026-12-07.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: engine does not support attention=hybrid for model_type=gemma4_text`

## Nguyên nhân và ghi chú

- `model_type = gemma4_text` (`Gemma4ForConditionalGeneration`) chưa có trong `engine/supported.json`. Attention hybrid: 42 layer, mẫu 5 `sliding_attention` + 1 `full_attention`, `sliding_window = 512`.
- Repo đa phương thức (`vision_config`, `audio_config`). Hub API khớp `params_total` 7996157418; phần ngôn ngữ 7828792362.
- Trong `config.json` có các trường ảnh hưởng KV mà `hf_fetch.py` chưa đọc: `text_config.global_head_dim = 512` (layer full) khác `head_dim = 256`; `text_config.num_kv_shared_layers = 18` (các layer cuối dùng chung KV, nếu tính như layer thường thì KV bị đếm thừa); `hidden_size_per_layer_input = 256`, `vocab_size_per_layer_input = 262144` (embedding theo layer, kiểu Gemma 3n/E4B). Đây là thiếu sót của tool, chưa sửa dữ liệu.
- Repo anh em `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB` chỉ có GGUF (Q4_K_M + mmproj), không có `config.json`, nên bỏ qua.

## Cần làm

1. `/add-architecture gemma4_text` (gồm `global_head_dim`, `num_kv_shared_layers`, embedding theo layer).
2. Bổ sung `hf_fetch.py` để đọc các trường trên, rồi chạy lại `profile --write`.
