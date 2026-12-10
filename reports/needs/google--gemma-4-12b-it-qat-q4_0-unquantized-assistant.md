# google/gemma-4-12B-it-qat-q4_0-unquantized-assistant

- Trạng thái: `candidate` (ẩn), chưa lên `provisional`.
- BLOCKER: mọi layer dùng lại KV (model assistant/drafter); KV cache thuộc model đích, không tính độc lập được.
- Cần: quyết định cách mô hình hoá model drafter (gắn với model đích) trong engine/schema (có thể qua `/add-architecture gemma4_unified_text`). Không sửa tay giá trị.
- Revision đã ghim: 18934064dd4c5c6cc3621f6381e7d377fc8cb7bd
