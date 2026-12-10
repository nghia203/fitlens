# google/gemma-4-E2B-it-qat-w4a16-ct

Trạng thái: candidate (ẩn). Cần sửa `tools/hf_fetch.py` để đọc dtype đóng gói.

- BLOCKER: packed dtypes ['I32'] in headers: số phần tử không phải số tham số (compressed-tensors w4a16).
- BLOCKER: header params 3923385355 vs Hub API 5506950723 lệch 28,76%.
- Không có per-layer params (tensor model.language_model.per_layer_model_projection.weight_shape).
- Không sửa tay số tham số; cần tool giải mã packing theo weight_shape.

## Đã xử lý (2026-12-10)

`hf_fetch.py` và `verify_hf.py` giờ đọc được compressed-tensors `pack-quantized`: mỗi phần tử I32 `*.weight_packed` chứa 32 / num_bits tham số; `weight_scale`, `weight_shape`, `weight_zero_point`, `weight_g_idx` không phải tham số. Đây cũng là cách converter llama.cpp (c09e86b `conversion/base.py` L629-650) giải nén về `*.weight`. Số tham số khớp Hub API; `verify_hf`: `agree`, đã promote.

Ghi chú: repo QAT có `lm_head.weight` riêng, dù `config` ghi `tie_word_embeddings = true`. Vì mâu thuẫn này, tool không chia trọng số theo layer, nên view "có vừa không" tính toàn model. Repo QAT cũng bỏ `k_proj`/`v_proj` ở các layer dùng chung KV, nên số tham số khác bản BF16.
