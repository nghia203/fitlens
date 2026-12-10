# google/gemma-4-31B-it-assistant: bỏ qua (model assistant/drafter)

Ngày 2026-12-10. Revision `627c5ec1458b9086b841a91e0512fd31fd2fbbf1`. Hồ sơ: `deprecated`.

- Mọi layer dùng lại KV của model chính; model chỉ chạy kèm model chính qua speculative decoding.
- Engine chưa mô hình hoá speculative decoding, nên không hiện riêng (quyết định của người duyệt 2026-12-10).
- Cần: khi có speculative decoding, đưa vào thành tuỳ chọn drafter của model chính.
