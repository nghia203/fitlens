# nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16 (candidate)

Revision: fb0ee0bc6b3f70342afd8d84cb80dbadbaa8a1fe

Blocker từ `tools/hf_fetch.py profile`:
- nemotron_h: 88 block kind nhưng num_hidden_layers=None; tool không đoán loại layer. Cần engine-engineer/chủ tool xem cách đọc cấu hình layer (config lồng nhau).
Ghi chú: không có per-layer params (tensor language_model.backbone.embeddings.weight).
