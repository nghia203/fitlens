# nvidia/Qwen3.8-27B-SoloSpec

- Trạng thái: bỏ qua (không tạo hồ sơ model).
- Lý do: repo là LoRA adapter (PEFT, `base_model_relation: adapter`, base `nvidia/Qwen3.8-27B-NVFP4`) dùng cho speculative decoding. Repo không có `config.json` (HTTP 404), chỉ có `adapter_config.json` và `adapter_model.safetensors`, nên `tools/hf_fetch.py profile` lỗi.
- Revision lúc kiểm tra: b535fa228a320ce81dd56e7faaef024eb8b93e3e
- Hướng xử lý: nếu cần, tạo hồ sơ cho model gốc `nvidia/Qwen3.8-27B-NVFP4`; adapter cần thiết kế riêng (không phải model độc lập).
