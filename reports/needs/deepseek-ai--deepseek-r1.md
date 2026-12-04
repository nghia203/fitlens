# deepseek-ai/DeepSeek-R1: blocker

Trạng thái: `candidate`.

Blocker từ `tools/hf_fetch.py profile`:

- Engine chưa hỗ trợ `attention=mla` cho `model_type=deepseek_v3` (chưa có golden case).

Ghi chú khác: MoE, `params_active` chưa được tự suy ra. Số tham số khớp Hub API (lệch 0,006%).

Cần: `engine-engineer` (`/add-architecture deepseek_v3`).
