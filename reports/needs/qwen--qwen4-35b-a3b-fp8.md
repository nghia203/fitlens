# Qwen/Qwen4-35B-A3B-FP8: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `96ea0a8503cae69ab63ba4710bce595e50d2998e`. Ngày 2026-12-10.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: engine does not support attention=hybrid for model_type=qwen4_moe_text`

## Nguyên nhân

- `model_type = qwen4_moe_text` dùng attention kiểu hybrid, chưa có golden case `formula` nên engine chưa tính được KV cache cho kiến trúc này. Giá trị kiến trúc giữ nguyên như tool đọc, không sửa tay.

## Cần làm

- `/add-architecture qwen4_moe_text`: viết golden case `formula`, sửa `engine/src` và `tools/refmodel.py`, rồi profile lại.

## Đã xử lý (2026-12-10)

Engine hỗ trợ `qwen4_moe_text` và `qwen4_exp_text` (llama.cpp arch `qwen4exp`, ggml-org/llama.cpp#33626). Layer `linear_attention` giữ state Gated DeltaNet như qwen3_next. Layer `full_attention` giữ K/V và thêm cache indexer QSA: 1 head, chỉ K, mỗi token `2 × index_head_dim` (khoá thô | khoá gộp), cùng kiểu `-ctk` (golden `formula-qwen4-qsa-indexer-llamacpp-f16-262k`). Hồ sơ được profile lại với `index_head_dim` và `indexer_compress_ratio` đọc từ config; `verify_hf`: `agree`, đã promote.

Còn thiếu: chia trọng số theo layer (tensor hyper-connection chưa được xếp chỗ), nên view "có vừa không" tính toàn bộ model. Cache indexer của vLLM chưa được mô hình hoá (view đồng thời vLLM báo lỗi thay vì đưa số sai).
