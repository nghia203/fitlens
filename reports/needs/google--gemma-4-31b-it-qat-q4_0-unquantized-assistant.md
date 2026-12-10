# google/gemma-4-31B-it-qat-q4_0-unquantized-assistant

BLOCKER từ `hf_fetch.py profile` (revision 96d4c8ca3cb38c107a8478587878124895d1e844):

- Mọi layer tái dùng KV (model assistant/drafter): KV cache thuộc model đích, không độc lập.

Chưa sửa giá trị; hồ sơ lưu ở trạng thái `candidate`.
