# zai-org/GLM-5.3-Flash — kẹt ở trạng thái candidate

Revision: 46a050bec13002ad29ee795c16e61cf4fa3c4a9c (2026-12-10)

## Blocker từ `tools/hf_fetch.py profile`

1. `head_dim in config (0) != k_proj tensor shape (128)`. Config ghi head_dim = 0 nhưng tensor k_proj cho 128. Không tự chọn giá trị; cần người xem lại hoặc tool đọc đúng quy ước của kiến trúc này.
2. `engine does not support attention=mla for model_type=glm5_next_text`. Cần `/add-architecture glm5_next_text` (engine-engineer, viết golden case trước).

## Ghi chú thêm

- Tensor `model.language_model.layers.45.mlp.experts.0.down_proj.weight_scale_inv` nằm ngoài num_hidden_layers=45 (có thể là lớp MTP), nên chưa tính được params theo từng layer.
- Số tham số tổng từ Hub API khớp trong 0,006%.

## Đã xử lý (2026-12-10)

Engine hỗ trợ `glm5_next_text` (llama.cpp arch `glm5-next`, `llama_memory_hybrid_idx`):

- **34 layer KDA**: state f32 cố định, bằng công thức Gated DeltaNet khi số head khoá = số head giá trị = 64, `head_dim` 128. Tool ghi `linear_attn_config` vào các trường `linear_*` (method `derived`).
- **11 layer `deepseek_sparse_attention`**: cache MLA chỉ K, rộng `kv_lora_rank + qk_rope_head_dim` = 512, cộng cache indexer k-pool `3 × index_head_dim` (khoá | gate | khoá gộp) mỗi token.
- Golden: `formula-glm5-next-mla-kpool-indexer-llamacpp-f16-262k` và `formula-glm5-next-kda-recurrent-state-1seq`.

Blocker `head_dim = 0` được gỡ: model MLA không dùng `head_dim`, và `k_proj` ở layer 0 thuộc layer KDA. Profile lại, `verify_hf` trả `agree`, đã promote.

Còn thiếu:
- Chia trọng số theo layer: tensor MTP `layers.45` nằm ngoài `num_hidden_layers`.
- Cache indexer của vLLM chưa được mô hình hoá.
- Tổng tham số gồm cả layer MTP, giống DeepSeek, vì GGUF mặc định của llama.cpp giữ MTP.
