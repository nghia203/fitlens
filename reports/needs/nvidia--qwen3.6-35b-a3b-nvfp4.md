# nvidia/Qwen3.6-35B-A3B-NVFP4: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `1355db6a052410cfd62085d94b58866fd0f2c3c5`. Ngày 2026-12-07.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: packed dtypes ['U8'] in headers: element count is not the parameter count`
- `BLOCKER: header params 21581478246 vs Hub API 18683860336 differ by 15.51%`

## Nguyên nhân

- Trọng số NVFP4 lưu dạng `U8` (2 giá trị FP4 mỗi byte), nhưng tên tensor không theo mẫu MXFP4 `*_blocks`, nên `hf_fetch.py` đếm 1 phần tử mỗi byte. Header ghi 16.423.321.600 phần tử U8. Repo còn trộn BF16 và F8_E4M3 (`quantization_config` có nhóm FP8 cho `linear_attn`), cùng vision tower và MTP head.
- Vì thế `params_total`, `params_language` và `params_active` (suy từ `params_total`) đều sai. Không sửa tay.

## Cần làm

- Lỗi tool: `hf_fetch.py` cần đếm tensor NVFP4 (`U8` + `weight_scale` FP8) là 2 tham số mỗi byte. Khi đã sửa, chạy lại `profile --write`.
- Kiến trúc `qwen3_5_moe_text` đã được engine hỗ trợ. Có thể đối chiếu với `data/models/qwen--qwen3.6-35b-a3b.json` (bản gốc BF16).
