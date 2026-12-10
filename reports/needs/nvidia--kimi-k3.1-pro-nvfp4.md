# nvidia/Kimi-K3.1-Pro-NVFP4

Trạng thái: `candidate` (ẩn). Revision 3af0462972c9cc07e5ba6e0867b44f961ce95e9b. Cập nhật 2026-12-10.

Đã giải quyết: đếm tham số NVFP4. Header sau giải nén có 2780110363392 tham số, khớp Hub API (Hub đếm U8 theo byte).

Blocker còn lại (từ `tools/hf_fetch.py profile`):

- Engine chưa hỗ trợ attention=mla cho model_type=kimi_linear (chưa có golden case). Cần `/add-architecture kimi_linear`.
- MoE: chưa suy được params_active (thiếu num_experts_per_tok và tensor routed-expert).
