# nvidia/NVIDIA-Nemotron-3.5-Bolt-E2B-2GB: bỏ qua (GGUF-only)

Ngày 2026-12-10. Revision `2d9e14bfc11f514814d65fd3c1f7126ded6cc524`.

- Repo chỉ có `Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf`, không có `config.json` nên `hf_fetch.py profile` trả 404 và không đọc được kiến trúc.
- Không ghi hồ sơ. Cần: tìm repo gốc (safetensors + config.json) của model này rồi profile repo đó.
