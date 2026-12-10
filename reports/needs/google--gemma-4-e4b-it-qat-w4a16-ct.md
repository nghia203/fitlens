# google/gemma-4-E4B-it-qat-w4a16-ct

Trạng thái: candidate (revision 6cd26aaa2357fb2bad8c51699a7558a4d1a965bb).

Blocker từ `tools/hf_fetch.py profile`:
- Header safetensors dùng dtype đóng gói `I32`: số phần tử không phải số tham số.
- Số tham số từ header (5260147608) lệch 38,92% so với Hub API (8612189514).

Ghi chú: không có per-layer params vì tensor `per_layer_model_projection.weight_shape` không phải layer/embedding/output.

Cần: tool hỗ trợ giải nén dtype đóng gói của compressed-tensors (w4a16). Không sửa tay giá trị.
