# nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4

Trạng thái: candidate.

- BLOCKER: nemotron_h: 88 block kinds for num_hidden_layers=None; không đoán loại layer.
- BLOCKER: dtype đóng gói ['U8'] trong header: số phần tử không bằng số tham số.
- BLOCKER: params theo header 73105368976 lệch Hub API 65769840138 (11,15%).
- Cần `/add-architecture nemotron_h` và cách đếm params cho NVFP4.
