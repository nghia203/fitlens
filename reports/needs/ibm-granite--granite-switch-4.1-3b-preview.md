# ibm-granite/granite-switch-4.1-3b-preview

- Trạng thái: `candidate` (ẩn).
- BLOCKER: `head_dim` không có trong config.json và không đo được từ shape tensor (tensor `model.switch.control_to_substitute_lut` không thuộc layer, embedding hay output).
- Không suy `head_dim` từ `hidden_size / num_attention_heads`.
- Cần: tool `hf_fetch.py` đọc được kiến trúc `granite_switch`, hoặc nguồn chính thức công bố `head_dim`. Revision: daf8e650d23e5f3574ec2cb1cc6e346a2f90d116.
