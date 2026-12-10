# nvidia/Kimi-K3.1-Pro-NVFP4

Trạng thái: `candidate` (ẩn).

Blocker từ `tools/hf_fetch.py profile` (revision 3af0462972c9cc07e5ba6e0867b44f961ce95e9b):

- Engine chưa hỗ trợ attention=mla cho model_type=kimi_linear (chưa có golden case). Cần `/add-architecture kimi_linear`.
- Header có dtype đóng gói ['U8']: số phần tử không bằng số tham số.
- Params từ header 1590244670208 lệch Hub API 1418739948288 là 12,09%.
- MoE: chưa suy được params_active (thiếu num_experts_per_tok và tensor routed-expert).
