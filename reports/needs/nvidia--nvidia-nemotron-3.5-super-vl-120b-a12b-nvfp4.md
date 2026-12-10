# nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4

Trạng thái: candidate. Ghim revision `ae1368329b1fc76b71534c5d04b87b35d9cc6e15`. Cập nhật 2026-12-10.

- Đã giải quyết: số layer (`llm_config` không có `num_hidden_layers`; nay lấy `len(layers_block_type)` như transformers).
- BLOCKER: dtype đóng gói ['U8'] trong header: số phần tử không bằng số tham số.
- BLOCKER: params theo header 73105368976 lệch Hub API 65769840138 (11,15%).
- Cần cách đếm params cho NVFP4 từ header đóng gói.
