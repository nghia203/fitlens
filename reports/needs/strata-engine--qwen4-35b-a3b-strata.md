# strata-engine/Qwen4-35B-A3B-Strata: bỏ qua

- Ngày kiểm: 2026-12-15, SHA Hub: 7075570aadec5c33168c9295521d032bc2b83c48
- Lý do: repo chỉ chứa GGUF (`Qwen4-35B-A3B-PLE-Q4.gguf`, `...Q8_0.gguf`), định dạng riêng `.strata` và một file `Loop.safetensors`. Không có `config.json` (HTTP 404), nên `tools/hf_fetch.py profile` không đọc được kiến trúc.
- Không tạo hồ sơ, không nhập tay số kiến trúc.
- Hướng xử lý: hồ sơ nên lấy từ repo gốc `Qwen/Qwen4-35B-A3B` (tag `base_model` của repo này). Quantization riêng của Strata cần nguồn riêng nếu muốn hỗ trợ.
