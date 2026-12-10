# ibm-granite/granite-4.2-8b-nvfp4

Trạng thái: `candidate` (bị chặn, chưa hiện).

## Blocker (từ `tools/hf_fetch.py profile`)

- `head_dim` không có trong config và không đo được từ shape tensor (không được suy từ hidden_size / num_heads).
- Header chứa dtype đóng gói `U8` (NVFP4): số phần tử không phải số tham số.
- Tổng tham số theo header (5.305.078.320) lệch Hub API (8.791.592.960) 39,66%.

## Cần

- Nguồn cho `head_dim` (config của repo gốc ibm-granite/granite-4.2-8b nếu người duyệt chấp nhận làm nguồn), và cách đếm tham số cho NVFP4.
