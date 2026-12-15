# nvidia/diffusiongemma-26B-A4B-it-NVFP4-SoloSpec: bỏ qua

Ngày 2026-12-15. Revision quan sát: `d1e4b351fb94f4d89a68bb495254a7071aabf6f5`.

## Nguyên nhân

- Repo là LoRA adapter (`library_name: peft`, có `adapter_config.json` và `adapter_model.safetensors`), không có `config.json`. `tools/hf_fetch.py profile` trả HTTP 404 ở `config.json`.
- Đây là adapter speculative decoding (SoloSpec) gắn vào `nvidia/diffusiongemma-26B-A4B-it-NVFP4`; không phải model độc lập để tính VRAM.

## Cần làm

- Profile model gốc `nvidia/diffusiongemma-26B-A4B-it-NVFP4`. Nếu cần mô hình hoá adapter, cần thiết kế riêng.
