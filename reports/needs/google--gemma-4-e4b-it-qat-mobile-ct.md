# google/gemma-4-E4B-it-qat-mobile-ct

Trạng thái: `candidate` (bị chặn, chưa hiện).

## Blocker (từ `tools/hf_fetch.py profile`)

- Header safetensors chứa dtype đóng gói `I32`, `I8`: số phần tử không phải số tham số.
- Tổng tham số theo header (1.185.984.144) lệch Hub API (8.667.239.754) 86,32%.
- Không có params theo layer: tensor `lm_head.weight_shape` không phải layer/embedding/output.

## Cần

- Cách tính số tham số cho checkpoint QAT đóng gói (int4/int8) trong `hf_fetch.py`, hoặc người duyệt xác nhận số tham số.
- Không tự sửa giá trị để vượt blocker.
