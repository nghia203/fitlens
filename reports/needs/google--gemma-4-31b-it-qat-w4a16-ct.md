# google/gemma-4-31B-it-qat-w4a16-ct

Trạng thái: candidate (revision 52f3f65bc7a02d555763bc923bd1d9094898219d).

Blocker từ `tools/hf_fetch.py profile`:
- Header safetensors dùng dtype đóng gói `I32`: số phần tử không phải số tham số.
- Số tham số từ header (7971699360) lệch 75,61% so với Hub API (32682375020).

Cần: tool hỗ trợ giải nén dtype đóng gói của compressed-tensors (w4a16) trước khi tính tham số. Không sửa tay giá trị.
