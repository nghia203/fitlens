# nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-BF16 (candidate)

Revision: e09a4cedb1787db1760375ee5539f222cae0c672

Blocker từ `tools/hf_fetch.py profile`:
- MoE: không suy được params_active (thiếu num_experts_per_tok và tensor routed-expert).
- engine chưa hỗ trợ attention=hybrid cho model_type=nemotron_h_puzzle (cần `/add-architecture nemotron_h_puzzle`).
Ghi chú: không có per-layer params (tensor language_model.backbone.embeddings.weight).
