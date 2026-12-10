# ibm-granite/granite-4.2-30b-nvfp4

Trạng thái: `candidate` (ẩn). Chưa thể lên `provisional`.

Blocker từ `tools/hf_fetch.py profile`:

- `head_dim` không có trong config và không đo được từ shape tensor.
- Header safetensors có dtype đóng gói (`U8`): số phần tử không phải số tham số.
- Tham số theo header (16828076928) lệch 42,52% so với Hub API (29276770304).

Không sửa tay giá trị.
