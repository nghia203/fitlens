# nvidia/NVIDIA-NemotronLabs-AI-for-Media-Sports-Tennis

Trạng thái: `candidate` (ẩn). Chưa thể lên `provisional`.

Blocker từ `tools/hf_fetch.py profile`:

- `head_dim` trong config (128) khác shape tensor `k_proj` (512). Cần người duyệt xác định nguồn đúng; tool không tự chọn.

Không sửa tay giá trị.
