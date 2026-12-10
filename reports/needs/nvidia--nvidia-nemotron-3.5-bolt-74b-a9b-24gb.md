# nvidia/NVIDIA-Nemotron-3.5-Bolt-74B-A9B-24GB

Trạng thái: candidate (ẩn). Revision: e0590ed2f3a564fd99725d9d891cb09deb7cc201

Blocker từ `tools/hf_fetch.py profile`:

- Engine chưa hỗ trợ attention=hybrid cho model_type=nemotron_h_puzzle (cần `/add-architecture nemotron_h_puzzle`, agent engine-engineer).
- Tham số theo header 43295549448 lệch Hub API 24558610440 (76,29%).
- MoE: không suy ra được params_active (thiếu num_experts_per_tok và tensor routed-expert).
