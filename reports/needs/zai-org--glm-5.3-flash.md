# zai-org/GLM-5.3-Flash — kẹt ở trạng thái candidate

Revision: 46a050bec13002ad29ee795c16e61cf4fa3c4a9c (2026-12-10)

## Blocker từ `tools/hf_fetch.py profile`

1. `head_dim in config (0) != k_proj tensor shape (128)`. Config ghi head_dim = 0 nhưng tensor k_proj cho 128. Không tự chọn giá trị; cần người xem lại hoặc tool đọc đúng quy ước của kiến trúc này.
2. `engine does not support attention=mla for model_type=glm5_next_text`. Cần `/add-architecture glm5_next_text` (engine-engineer, viết golden case trước).

## Ghi chú thêm

- Tensor `model.language_model.layers.45.mlp.experts.0.down_proj.weight_scale_inv` nằm ngoài num_hidden_layers=45 (có thể là lớp MTP), nên chưa tính được params theo từng layer.
- Số tham số tổng từ Hub API khớp trong 0,006%.
