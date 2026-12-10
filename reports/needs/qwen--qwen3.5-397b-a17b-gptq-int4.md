# Qwen/Qwen3.5-397B-A17B-GPTQ-Int4

Trạng thái: `candidate` (ẩn). Chưa thể lên `provisional`.

Blocker từ `tools/hf_fetch.py profile`:

- Header safetensors có dtype đóng gói (`I32`, GPTQ): số phần tử không phải số tham số.
- Tham số theo header (68849756144) lệch 82,93% so với Hub API (403397928944).

Không sửa tay giá trị.
