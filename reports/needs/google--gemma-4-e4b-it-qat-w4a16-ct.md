# google/gemma-4-E4B-it-qat-w4a16-ct

Trạng thái: candidate (revision 6cd26aaa2357fb2bad8c51699a7558a4d1a965bb).

Blocker từ `tools/hf_fetch.py profile`:
- Header safetensors dùng dtype đóng gói `I32`: số phần tử không phải số tham số.
- Số tham số từ header (5260147608) lệch 38,92% so với Hub API (8612189514).

Ghi chú: không có per-layer params vì tensor `per_layer_model_projection.weight_shape` không phải layer/embedding/output.

Cần: tool hỗ trợ giải nén dtype đóng gói của compressed-tensors (w4a16). Không sửa tay giá trị.

## Đã xử lý (2026-12-10)

`hf_fetch.py` và `verify_hf.py` giờ đọc được compressed-tensors `pack-quantized`: mỗi phần tử I32 `*.weight_packed` chứa 32 / num_bits tham số; `weight_scale`, `weight_shape`, `weight_zero_point`, `weight_g_idx` không phải tham số. Đây cũng là cách converter llama.cpp (c09e86b `conversion/base.py` L629-650) giải nén về `*.weight`. Số tham số khớp Hub API; `verify_hf`: `agree`, đã promote.

Ghi chú: repo QAT có `lm_head.weight` riêng, dù `config` ghi `tie_word_embeddings = true`. Vì mâu thuẫn này, tool không chia trọng số theo layer, nên view "có vừa không" tính toàn model. Repo QAT cũng bỏ `k_proj`/`v_proj` ở các layer dùng chung KV, nên số tham số khác bản BF16.
