# ibm-granite/granite-4.2-30b-mxfp4

Trạng thái: `candidate` (ẩn). Revision 8d0c2fb8cf713cae830f1f315925104b0f375b72.

Blocker từ `tools/hf_fetch.py profile`:

- `head_dim` không có trong config và không đo được từ shape tensor (không được suy từ hidden_size / num_heads).
- Header safetensors có dtype đóng gói `U8` (MXFP4): số phần tử không bằng số tham số.
- Số tham số theo header (15938883584) lệch 45,56% so với Hub API (29276770304).

Cần: công cụ hỗ trợ đếm tham số cho MXFP4 và nguồn xác nhận `head_dim` (ví dụ bản bf16 gốc của model) trước khi nâng lên `provisional`.
