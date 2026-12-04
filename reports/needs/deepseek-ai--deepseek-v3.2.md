# deepseek-ai/DeepSeek-V3.2: blocker

Trạng thái: `candidate`. Cập nhật 2026-12-04.

`deepseek_v3` (MLA) đã có golden case và được engine hỗ trợ (`formula-deepseek-v3-mla-f16-32k`), nhưng V3.2 **không dùng chung được** công thức đó:

- V3.2 thêm DeepSeek Sparse Attention với "lightning indexer". Config có `index_head_dim: 128`, `index_n_heads: 64`, `index_topk: 2048`.
- Indexer lưu thêm một key `index_head_dim` cho mỗi token, mỗi layer. Engine hiện chỉ tính `kv_lora_rank + qk_rope_head_dim = 576` phần tử nên sẽ thiếu phần này.
- Chưa có nguồn gốc xác nhận kiểu dữ liệu và scale của cache indexer trong llama.cpp/vLLM, nên chưa viết được golden case. Không đoán.

Cần: `engine-engineer` thêm thành phần cache indexer (trường mới `index_head_dim` trong hồ sơ model + golden case có nguồn từ mã runtime), rồi thêm `deepseek_v32` vào `engine/supported.json`.

Đã giải quyết khác: `params_active` giờ được tính từ header (40961501216).
