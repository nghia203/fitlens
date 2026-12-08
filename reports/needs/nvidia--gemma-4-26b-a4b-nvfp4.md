# nvidia/Gemma-4-26B-A4B-NVFP4: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `a19cfe00be84568a6867111c9a68c9c44fdcffe6`. Ngày 2026-12-07, cập nhật 2026-12-08.

## Blocker còn lại (chạy thử `tools/hf_fetch.py profile` ngày 2026-12-08, chưa `--write`)

- `BLOCKER: packed dtypes ['U8'] in headers: element count is not the parameter count`
- `BLOCKER: header params 15814340686 vs Hub API 14386941232 differ by 9.92%`

## Nguyên nhân

- NVFP4 lưu dạng `U8` (2 giá trị mỗi byte) nhưng tên tensor không phải `*_blocks`, nên tool đếm 1 phần tử mỗi byte. `params_total` và `params_language` sai.

## Đã xử lý (2026-12-08)

- Engine đã hỗ trợ `gemma4_text` (golden `formula-gemma4-26b-a4b-kv-global-heads-f16-32k`): layer full dùng `global_head_dim = 512` và `num_global_key_value_heads = 2` (vì `attention_k_eq_v = true`), vẫn cache cả K lẫn V.
- `hf_fetch.py` đọc `top_k_experts` (= 8) làm `num_experts_per_tok`, và đọc `global_head_dim`, `num_global_key_value_heads`, `attention_k_eq_v`, `num_kv_shared_layers`. Blocker `MoE: cannot derive params_active` không còn xuất hiện, nhưng `params_active` vẫn sẽ sai cho tới khi đếm NVFP4 đúng.

## Cần làm

1. Sửa `hf_fetch.py` (và `verify_hf.py`) để đếm NVFP4 đúng.
2. Chạy lại `profile --write`, rồi `tools/verify_hf.py`.
