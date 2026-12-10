# nvidia/NVIDIA-NemotronLabs-AI-for-Media-Sports-Basketball: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `632ddf0d709b0d3d550e2567a5745c067d8ee08f`. Ngày 2026-12-10.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: head_dim in config (128) != k_proj tensor shape (512)`

## Nguyên nhân

- `config.json` ghi `head_dim = 128`, nhưng shape tensor `k_proj` cho 512 (với `num_key_value_heads = 2`, tức head_dim thực tế có thể là 256). Hai nguồn mâu thuẫn; không tự chọn giá trị.

## Cần làm

- Người duyệt xác định head_dim đúng (đối chiếu modeling code của NemotronH_Nano_Omni_Reasoning_V3) hoặc sửa tool nếu đọc sai shape.
