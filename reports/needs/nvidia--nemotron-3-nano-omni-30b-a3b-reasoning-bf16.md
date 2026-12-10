# nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16

Trạng thái: `candidate` (ẩn).

BLOCKER: head_dim trong config (128) != hình dạng tensor k_proj (512). Giá trị không được sửa tay.
Cần người duyệt hoặc engineer kiểm tra cách hf_fetch.py đọc head_dim cho kiến trúc này (có thể liên quan lớp attention lai/Mamba hoặc tiền tố tensor `language_model.backbone`).
Ghi chú khác: không có params theo layer (tensor language_model.backbone.embeddings.weight không được phân loại).
Commit: e5e9932441de940c9a62185c870ea5bcd4cd24e2
