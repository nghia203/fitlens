# Qwen/Qwen3.8-Flash-Next

Trạng thái: candidate (ẩn). Cần `engine-engineer` / `/add-architecture qwen4_exp_text`.

- BLOCKER: engine does not support attention=hybrid for model_type=qwen4_exp_text (chưa có golden case).
- Không có per-layer params: tensor model.language_model.hyper_connection_mixer.hc_norm.weight không thuộc layer/embedding/output; cần tool hiểu hyper-connection.
- Số tham số Hub API khớp header trong 0,000%.
