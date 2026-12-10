# microsoft/Dayhoff-170M-GRS-SS-134000

- Trạng thái: candidate (ẩn)
- Revision: 1e26b9a5166cdf45929d39aa3bdc4bcf2f3ecf3d
- Blocker: `head_dim` không có trong config.json và không đo được từ shape tensor (model_type jamba, attention gqa).
- Không suy head_dim từ hidden_size / num_attention_heads (quy tắc dữ liệu 5).
- Cần: nguồn công bố head_dim (model card, bài báo, code modeling) hoặc cải tiến hf_fetch.py để đọc từ tensor Jamba; sau đó chạy lại profile --write.
- Ghi chú tool: tensor model.final_layernorm.weight không được phân loại (không có per-layer params).
