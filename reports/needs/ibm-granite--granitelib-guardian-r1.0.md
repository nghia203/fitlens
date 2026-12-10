# ibm-granite/granitelib-guardian-r1.0: bỏ qua

Ngày 2026-12-10. Không có hồ sơ.

## Nguyên nhân

- `config.json` ở gốc repo trả 404. Repo là thư viện adapter LoRA/aLoRA (`adapter_config.json`, `adapter_model.safetensors` theo thư mục con) trên các model nền Granite, không phải model độc lập có kiến trúc riêng.
- Hồ sơ nên tạo cho model nền (ví dụ granite-4.0-micro, granite-4.1-30b), không phải cho thư viện adapter.
