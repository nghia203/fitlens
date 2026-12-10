# mistralai/Mistral-Large-4-1T-A52B (candidate)

Revision: 6c0166e17ab8a3d504ff1553804abec9fb0993dc

Blocker từ `tools/hf_fetch.py profile`:
- indexer_types có layer không phải full: engine gán cache indexer riêng cho mọi attention layer.
- head_dim trong config (64) khác hình dạng tensor k_proj (32). Không tự sửa giá trị; cần người xem lại.
- engine chưa hỗ trợ attention=mla cho model_type=mistral_large4_text (cần `/add-architecture mistral_large4_text`, engine-engineer).
Ghi chú: không có per-layer params (tensor lerope.alpha không thuộc layer/embedding/output).
