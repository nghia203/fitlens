# google/gemma-4-E2B-it-assistant

Trạng thái: `candidate` (ẩn).

Blocker từ `tools/hf_fetch.py profile` (revision 2d874ef7d29f9a30599a1e4b3c1cbc9595f005df):

- Mọi layer dùng lại KV (model assistant/drafter): KV cache thuộc model đích, không đứng độc lập. Cần quyết định cách mô hình hoá drafter (gắn vào model đích) trước khi lên `provisional`.
- Không tách được params theo layer: tensor `masked_embedding.token_ordering` không thuộc layer, embedding hay output.

Cần: engine-engineer / người duyệt quyết định mô hình hoá model drafter.
