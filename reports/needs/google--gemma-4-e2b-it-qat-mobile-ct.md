# google/gemma-4-E2B-it-qat-mobile-ct

Trạng thái: candidate (ẩn).

Blocker từ `tools/hf_fetch.py`:
- Header safetensors dùng dtype đóng gói (I32, I8): số phần tử không phải số tham số.
- Số tham số từ header (891586985) lệch 83,87% so với Hub API (5525825091).

Cần: tool hỗ trợ đọc dtype đóng gói (QAT) hoặc người duyệt xác nhận số tham số. Không sửa tay giá trị.
