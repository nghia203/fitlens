# google/gemma-4-E4B-it-qat-q4_0-unquantized-assistant

Trạng thái: candidate (ẩn).

Blocker từ `tools/hf_fetch.py`:
- Mọi layer dùng lại KV (model assistant/drafter): KV cache thuộc model đích, không đứng độc lập.

Cần: quyết định có mô hình hoá drafter như thành phần của model đích hay không (engine chưa hỗ trợ).
