# google/gemma-4-E2B-it-qat-w4a16-ct

Trạng thái: candidate (ẩn). Cần sửa `tools/hf_fetch.py` để đọc dtype đóng gói.

- BLOCKER: packed dtypes ['I32'] in headers: số phần tử không phải số tham số (compressed-tensors w4a16).
- BLOCKER: header params 3923385355 vs Hub API 5506950723 lệch 28,76%.
- Không có per-layer params (tensor model.language_model.per_layer_model_projection.weight_shape).
- Không sửa tay số tham số; cần tool giải mã packing theo weight_shape.
