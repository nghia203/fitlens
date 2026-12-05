# Qwen/Qwen3-14B-AWQ

Trạng thái: candidate (bị chặn, chưa lên provisional).

Nguyên nhân (từ `tools/hf_fetch.py profile`):
- BLOCKER: header safetensors có dtype đóng gói ['I32']; số phần tử không phải số tham số.
- BLOCKER: số tham số đếm từ header là 3323878400, Hub API báo 14768307200, lệch 77,49%.

Cần: tool hỗ trợ đếm tham số cho AWQ (đóng gói int4 vào I32) hoặc người duyệt quyết định dùng số của Hub API. Không sửa giá trị bằng tay.
