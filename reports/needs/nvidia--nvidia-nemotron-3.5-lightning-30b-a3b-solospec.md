# nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-SoloSpec: bỏ qua

Ngày 2026-12-15. Revision quan sát: `8f01660ad4665bd330d83f98b753b968b716b4a3`.

## Nguyên nhân

- Repo là LoRA adapter (`library_name: peft`, có `adapter_config.json` và `adapter_model.safetensors`), không có `config.json`. `tools/hf_fetch.py profile` trả HTTP 404 ở `config.json`.
- Đây là adapter speculative decoding (SoloSpec) gắn vào `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`; không phải model độc lập để tính VRAM.

## Cần làm

- Profile model gốc `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4`. Nếu cần mô hình hoá adapter, cần thiết kế riêng (ngoài phạm vi hồ sơ model hiện tại).
