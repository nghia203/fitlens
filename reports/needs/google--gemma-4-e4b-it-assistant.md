# google/gemma-4-E4B-it-assistant: bỏ qua (model assistant/drafter)

Ngày 2026-12-10. Revision `8d0031ea8c2109e2b1e86bb9368a4539b537f80a`. Hồ sơ: `deprecated`.

- Mọi layer dùng lại KV của model chính; model chỉ chạy kèm model chính qua speculative decoding.
- Engine chưa mô hình hoá speculative decoding, nên không hiện riêng (quyết định của người duyệt 2026-12-10).
- Cần: khi có speculative decoding, đưa vào thành tuỳ chọn drafter của model chính.
