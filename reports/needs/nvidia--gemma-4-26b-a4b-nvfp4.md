# nvidia/Gemma-4-26B-A4B-NVFP4: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `a19cfe00be84568a6867111c9a68c9c44fdcffe6`. Ngày 2026-12-07.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: packed dtypes ['U8'] in headers: element count is not the parameter count`
- `BLOCKER: header params 15814340686 vs Hub API 14386941232 differ by 9.92%`
- `BLOCKER: MoE: cannot derive params_active (need num_experts_per_tok and routed-expert tensors)`
- `BLOCKER: engine does not support attention=hybrid for model_type=gemma4_text`

## Nguyên nhân

- NVFP4 lưu dạng `U8` (2 giá trị mỗi byte) nhưng tên tensor không phải `*_blocks`, nên tool đếm 1 phần tử mỗi byte. `params_total` và `params_language` sai.
- Lỗi tool: `config.json` (`text_config`) ghi số expert mỗi token là `top_k_experts: 8`, không phải `num_experts_per_tok`. `hf_fetch.py` không đọc khoá này nên không suy được `params_active`.
- Lỗi tool: `text_config` có `global_head_dim: 512` cho các layer `full_attention`, còn `head_dim: 256` cho layer sliding. Hồ sơ chỉ ghi `head_dim = 256`. Nếu engine dùng giá trị này cho mọi layer thì KV cache của layer full sẽ bị tính thiếu một nửa.
- Engine chưa hỗ trợ `gemma4_text` (hybrid sliding/full, 5:1, `sliding_window` 1024). Cần `/add-architecture gemma4_text`.

## Cần làm

1. Sửa `hf_fetch.py`: đếm NVFP4, đọc `top_k_experts`, đọc `global_head_dim`.
2. `/add-architecture gemma4_text` (engine-engineer), kèm golden case `formula`.
3. Chạy lại `profile --write`.
