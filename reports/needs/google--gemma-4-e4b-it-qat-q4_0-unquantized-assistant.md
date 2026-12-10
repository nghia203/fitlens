# google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant: bỏ qua (model assistant/drafter)

Ngày 2026-12-10. Revision `27f8d204f09f2be353d6ff0bf0d012792b13c79f`. Hồ sơ: `deprecated`.

- Mọi layer dùng lại KV của model chính; model chỉ chạy kèm model chính qua speculative decoding.
- Engine chưa mô hình hoá speculative decoding, nên không hiện riêng (quyết định của người duyệt 2026-12-10).
- Cần: khi có speculative decoding, đưa vào thành tuỳ chọn drafter của model chính.
