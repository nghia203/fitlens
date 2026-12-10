# ibm-granite/granite-switch-4.1-30b

- Trạng thái: candidate (ẩn)
- BLOCKER: `head_dim` không có trong config.json và không đo được từ shape tensor (hf_fetch.py profile).
- Không suy head_dim từ hidden_size / num_attention_heads (quy tắc dữ liệu 5).
- Ghi chú thêm: tensor `model.switch.control_to_substitute_lut` không thuộc layer/embedding/output nên không tính được params theo layer.
- Cần: người duyệt hoặc cập nhật hf_fetch.py cho kiến trúc granite_switch (đo head_dim từ shape q_proj/k_proj).
