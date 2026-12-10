# nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4

Trạng thái: candidate (ẩn).

Blocker từ `tools/hf_fetch.py profile`:

- head_dim trong config (128) khác hình dạng tensor k_proj (512). Không tự chọn giá trị; cần người xem lại hoặc sửa tool.
