# deepseek-ai/DeepSeek-V3.2: blocker

Trạng thái hồ sơ: `deprecated` (danh mục chỉ giữ model ra mắt sau 2025-12-05). Cập nhật 2026-12-05.

## Đã giải quyết: phần engine

- Engine (`engine/src/memory.ts`) và `tools/refmodel.py` đã tính cache key của lightning indexer (`index_head_dim`) từ commit ffd042f / 540f074. `deepseek_v32` đã có trong `engine/supported.json`. Schema model có trường `index_head_dim`, schema golden có `indexer_dtype`.
- Hai ca `formula-deepseek-v32-dsa-llamacpp-f16-32k` và `formula-deepseek-v32-dsa-vllm-bf16-32k` (`candidate`, not_gated): TS và Python khớp 0,0000%.
- Ngày 2026-12-05 đã đối chiếu lại nguồn tại đúng commit được ghim:
  - llama.cpp 1579b02, `src/llama-kv-cache-dsa.cpp`: `kv_lid` dùng `hparams_lid` với `n_head_kv = 1`, `n_embd_head_k_full = indexer_head_size`, cùng `type_k` với cache chính. `src/llama-kv-cache.cpp`: `has_v = !is_mla`, nên chỉ có K. Cờ `is_indexer` chỉ đổi tham số RoPE, không đổi kiểu dữ liệu. `src/llama-model.cpp`: `filter_lid = il < n_layer()`, trong đó `n_layer() = n_layer_all - n_layer_nextn` (`src/llama-hparams.cpp`), nên layer MTP không có trong cache.
  - vLLM e9316b5, `vllm/model_executor/models/deepseek_v2.py`: `DeepseekV32IndexerCache(head_dim = head_dim + head_dim // 128 * 4, dtype = torch.uint8)`, spec `MLAAttentionSpec(num_kv_heads = 1)`. `index_topk_freq` mặc định 1, nên mọi layer trunk đều có indexer.
  - DeepSeek-V3.2 a7e62ac: `config.json` có `index_head_dim = 128`, `num_hidden_layers = 61`, `num_nextn_predict_layers = 1`, không có `index_topk_freq`. `inference/model.py`: `k_cache` float8_e4m3fn [.., 128] + `k_scale_cache` float32 [.., 128 // 128].

## Còn thiếu (ngoài phạm vi engine-engineer)

1. Hồ sơ `data/models/deepseek-ai--deepseek-v3.2.json` chưa có trường `index_head_dim`. Cần curator chạy `tools/hf_fetch.py profile deepseek-ai/DeepSeek-V3.2 --write` (hàm parse đã đọc trường này). Hồ sơ đang `deprecated`, nên chỉ cần làm nếu muốn dùng lại.
2. Hai ca formula DSA vẫn là `candidate`. Cần người kiểm ghi verdict, rồi mới `tools/promote.py`.
3. Engine chưa mô hình hoá `kv-cache-dtype fp8` của vLLM cho V3.2 (`fp8_ds_mla` = 656 byte/token/layer cho phần MLA). Engine cũng chưa tính phần đệm page size, nếu allocator của vLLM gộp nhóm cache indexer với nhóm MLA. Chưa có ca đo thật (`memory`) cho V3.2.
