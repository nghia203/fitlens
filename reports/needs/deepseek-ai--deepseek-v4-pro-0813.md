# deepseek-ai/DeepSeek-V4-Pro-0813: blocker

Trạng thái hồ sơ: `candidate` (`data/models/deepseek-ai--deepseek-v4-pro-0813.json`). Revision ghim: `72e1d3230f6c080a530b0a1d46f8eb4602340597`. Ngày 2026-12-07.

## Blocker do `tools/hf_fetch.py` báo

- `BLOCKER: packed dtypes ['I8'] in headers: element count is not the parameter count`
- `BLOCKER: header params 889484881098 vs Hub API 1650497936906 differ by 46.11%`

## Nguyên nhân

Giống `deepseek-ai/DeepSeek-V4-Flash-0731` (xem `reports/needs/deepseek-ai--deepseek-v4-flash-0731.md`):

1. `config.json` có `expert_dtype: fp4`: trọng số expert là FP4 đóng gói trong tensor `I8` (2 giá trị mỗi byte). `count_params` chỉ nhân đôi tensor tên `*_blocks` (MXFP4 kiểu gpt-oss), nên đếm `I8` là 1 phần tử/byte. Mọi giá trị `params_*` trong hồ sơ (`params_total`, `params_language`, `params_mtp`, `params_active`) đều sai, không dùng được.
2. Lỗi tool chưa có blocker riêng: `detect_attention` trả `mqa` (vì `num_key_value_heads = 1`, không có `kv_lora_rank`). Config có `compress_ratios` theo từng layer (xen kẽ 128 và 4, cuối là 0), `sliding_window = 128`, `index_head_dim = 128`, `index_topk = 1024`. Đây là attention nén + thưa có indexer, không phải MQA chuẩn. Chỉ sửa cách đếm FP4 thì hồ sơ sẽ lên `provisional` với `engine_supported = true` và engine tính KV cache sai.

## Cần làm

- Người sửa tool: đếm tensor `I8` đóng gói FP4 (theo `expert_dtype` / `quantization_config`) là 2 tham số mỗi byte; nhận diện `compress_ratios` là kiểu attention riêng.
- `/add-architecture deepseek_v4`: golden case `formula` cho KV cache nén theo `compress_ratios` + cache indexer + cửa sổ trượt, sửa cả `engine/src` và `tools/refmodel.py`.
- Sau đó chạy lại `uv run python3 tools/hf_fetch.py profile deepseek-ai/DeepSeek-V4-Pro-0813 --write`.
