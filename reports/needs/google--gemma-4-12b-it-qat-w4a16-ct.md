# google/gemma-4-12B-it-qat-w4a16-ct

Trạng thái: candidate (ẩn). Cần sửa `tools/hf_fetch.py` để đọc dtype đóng gói.

- BLOCKER: packed dtypes ['I32'] in headers: số phần tử không phải số tham số (compressed-tensors w4a16).
- BLOCKER: header params 3769533120 vs Hub API 12966363184 lệch 70,93%.
- Không có per-layer params (tensor model.vision_embedder.patch_dense.bias).
- Không sửa tay số tham số; cần tool giải mã packing theo weight_shape.
