# Qwen/Qwen3.8-Flash-Next

Trạng thái: candidate (ẩn). Cần `engine-engineer` / `/add-architecture qwen4_exp_text`.

- BLOCKER: engine does not support attention=hybrid for model_type=qwen4_exp_text (chưa có golden case).
- Không có per-layer params: tensor model.language_model.hyper_connection_mixer.hc_norm.weight không thuộc layer/embedding/output; cần tool hiểu hyper-connection.
- Số tham số Hub API khớp header trong 0,000%.

## Đã xử lý (2026-12-10)

Engine hỗ trợ `qwen4_moe_text` và `qwen4_exp_text` (llama.cpp arch `qwen4exp`, ggml-org/llama.cpp#33626). Layer `linear_attention` giữ state Gated DeltaNet như qwen3_next. Layer `full_attention` giữ K/V và thêm cache indexer QSA: 1 head, chỉ K, mỗi token `2 × index_head_dim` (khoá thô | khoá gộp), cùng kiểu `-ctk` (golden `formula-qwen4-qsa-indexer-llamacpp-f16-262k`). Hồ sơ được profile lại với `index_head_dim` và `indexer_compress_ratio` đọc từ config; `verify_hf`: `agree`, đã promote.

Còn thiếu: chia trọng số theo layer (tensor hyper-connection chưa được xếp chỗ), nên view "có vừa không" tính toàn bộ model. Cache indexer của vLLM chưa được mô hình hoá (view đồng thời vLLM báo lỗi thay vì đưa số sai).
