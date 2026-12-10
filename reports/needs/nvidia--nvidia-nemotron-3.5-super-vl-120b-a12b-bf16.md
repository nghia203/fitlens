# nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16

Trạng thái: candidate.

- BLOCKER: nemotron_h: 88 block kinds for num_hidden_layers=None; công cụ không đoán loại layer (cần `/add-architecture nemotron_h` hoặc đọc cấu hình layer từ language_model config).
- Không có số params theo layer (tensor language_model.backbone.embeddings.weight không phải layer/embedding/output theo tool).
- Kiến trúc: NemotronH_Omni_Reasoning_V3 (VL, hybrid).
