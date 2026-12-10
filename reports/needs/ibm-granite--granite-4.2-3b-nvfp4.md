# ibm-granite/granite-4.2-3b-nvfp4

Trạng thái: `candidate` (ẩn). Chưa thể lên `provisional`.

Blocker từ `tools/hf_fetch.py profile`:

- `head_dim` không có trong config và không đo được từ shape tensor.
- Header safetensors có dtype đóng gói (`U8`), nên số phần tử không phải số tham số.
- Tham số theo header (2283482160) lệch 37,61% so với Hub API (3659737600).

Không sửa tay giá trị. Cần mở rộng tool để đọc `head_dim` và giải mã NVFP4 đóng gói, hoặc người duyệt cung cấp nguồn cho `head_dim`.
