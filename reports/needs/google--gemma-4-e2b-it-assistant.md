# google/gemma-4-E2B-it-assistant: bỏ qua (model assistant/drafter)

Ngày 2026-12-10. Revision `2d874ef7d29f9a30599a1e4b3c1cbc9595f005df`. Hồ sơ: `deprecated`.

- Mọi layer dùng lại KV của model chính; model chỉ chạy kèm model chính qua speculative decoding.
- Engine chưa mô hình hoá speculative decoding, nên không hiện riêng (quyết định của người duyệt 2026-12-10).
- Cần: khi có speculative decoding, đưa vào thành tuỳ chọn drafter của model chính.
