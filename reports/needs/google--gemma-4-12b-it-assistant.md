# google/gemma-4-12B-it-assistant: bỏ qua (model assistant/drafter)

Ngày 2026-12-10. Revision `3b0b0a4a3b31b5556516329227fb55f275c23c9f`. Hồ sơ: `deprecated`.

- Mọi layer dùng lại KV của model chính; model chỉ chạy kèm model chính qua speculative decoding.
- Engine chưa mô hình hoá speculative decoding, nên không hiện riêng (quyết định của người duyệt 2026-12-10).
- Cần: khi có speculative decoding, đưa vào thành tuỳ chọn drafter của model chính.
