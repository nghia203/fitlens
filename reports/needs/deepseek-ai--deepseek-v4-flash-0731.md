# deepseek-ai/DeepSeek-V4-Flash-0731: blocker

Trạng thái hồ sơ: `candidate`. Revision ghim: `7872f01b1d1fe23eabc4c98b48bffcef5a386062`. Ngày 2026-12-07.

## Blocker do `tools/hf_fetch.py` báo

- `BLOCKER: packed dtypes ['I8'] in headers: element count is not the parameter count`
- `BLOCKER: header params 165265454782 vs Hub API 304180418494 differ by 45.67%`

## Nguyên nhân

1. Trọng số expert lưu dạng FP4 đóng gói trong tensor dtype `I8` (2 giá trị mỗi byte), kèm scale `F8_E8M0`. `count_params` chỉ nhân đôi với tensor tên `*_blocks` (kiểu MXFP4 của gpt-oss), nên đếm `I8` là 1 phần tử/byte. Vì vậy số tham số từ header và từ Hub API lệch nhau. Chưa giá trị `params_*` nào trong hồ sơ dùng được.
2. Lỗi tool (chưa có blocker riêng nhưng phải sửa trước khi lên `provisional`): `detect_attention` trả `mqa` chỉ vì `num_key_value_heads = 1` và không có `kv_lora_rank`. `config.json` của model_type `deepseek_v4` có `compress_ratios` (theo từng layer), `sliding_window = 128`, `index_head_dim = 128`, `index_topk = 512`. Đây là attention nén + thưa có indexer, không phải MQA chuẩn. Nếu chỉ sửa cách đếm FP4, tool sẽ cho hồ sơ lên `provisional` với `engine_supported = true` và engine sẽ tính KV cache sai.

## Cần làm

- Người sửa tool: đếm tensor `I8` đóng gói FP4 (theo `expert_dtype` / `quantization_config`) là 2 tham số mỗi byte; nhận diện `compress_ratios` là kiểu attention riêng (không phải `mqa`).
- `/add-architecture deepseek_v4`: engine-engineer viết golden case `formula` cho KV cache nén theo `compress_ratios` + cache indexer + cửa sổ trượt, sửa cả `engine/src` và `tools/refmodel.py`, rồi thêm vào `engine/supported.json`.
- Sau đó chạy lại `uv run python3 tools/hf_fetch.py profile deepseek-ai/DeepSeek-V4-Flash-0731 --write`.
