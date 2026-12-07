# Qwen/Qwen3-14B-AWQ: blocker

Trạng thái: `candidate` (ẩn). Không sửa giá trị để vượt blocker.

- BLOCKER: header safetensors có dtype đóng gói ['I32'] (AWQ 4-bit); số phần tử không phải số tham số.
- BLOCKER: params từ header 3.323.878.400 so với Hub API 14.768.307.200, lệch 77,49%.

Cần: `hf_fetch.py` giải mã AWQ packed (8 giá trị 4-bit trong mỗi I32, bỏ qua qzeros/scales) trước khi `params_total` đáng tin.
