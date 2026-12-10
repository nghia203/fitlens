# microsoft/Dayhoff-3b-UR90-10000

- Trạng thái: candidate (ẩn)
- Revision: 075eb2fb7af41883f586145572e96b82aa2a7db9
- Blocker: `head_dim` không có trong config.json và không đo được từ shape tensor (model_type jamba, attention gqa).
- Không suy head_dim từ hidden_size / num_attention_heads (quy tắc dữ liệu 5).
- Cần: nguồn công bố head_dim (model card, bài báo, code modeling) hoặc cải tiến hf_fetch.py để đọc từ tensor Jamba; sau đó chạy lại profile --write.
- Ghi chú tool: tensor model.final_layernorm.weight không được phân loại (không có per-layer params).
