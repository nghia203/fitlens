# google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant: bỏ qua (model assistant/drafter)

Ngày 2026-12-10. Revision `9537141506fe8875b3ed45b264af13580cb29166`. Hồ sơ: `deprecated`.

- Mọi layer dùng lại KV của model chính; model chỉ chạy kèm model chính qua speculative decoding.
- Engine chưa mô hình hoá speculative decoding, nên không hiện riêng (quyết định của người duyệt 2026-12-10).
- Cần: khi có speculative decoding, đưa vào thành tuỳ chọn drafter của model chính.
