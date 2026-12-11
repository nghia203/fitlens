# kindlingai/glm-5.3-exlr8-k2-k3-k4

Trạng thái: `candidate` (ẩn). Cập nhật 2026-12-11.

Đã giải quyết: engine hỗ trợ `glm_moe_dsa` (MLA + indexer chỉ ở layer `full`).

Blocker còn lại: trọng số lưu theo định dạng lượng tử trellis riêng (`*.trellis.*`, `k2/k3/k4.index`), nên số phần tử trong header không phải số tham số và không suy được `params_active`. Không đoán.
