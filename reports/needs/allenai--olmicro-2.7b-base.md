# allenai/olmicro-2.7b-base: blocker

Trạng thái hồ sơ: `candidate` (`data/models/allenai--olmicro-2.7b-base.json`, revision `7a7826f1f95306b8e8f11da69a4ae6905dceab89`). Cập nhật 2026-12-07.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: engine does not support attention=hybrid for model_type=olmicro`
- Attention `hybrid` có trong `engine/supported.json`, nhưng `olmicro` chưa có golden case trong `model_types_with_golden_case`, nên tool không cho lên `provisional`.

## Kiến trúc đọc được từ config

- `layer_types`: 24 `linear_attention` + 6 `full_attention` (30 layer). Có các trường trạng thái hồi quy kiểu Gated DeltaNet: `linear_conv_kernel_dim`, `linear_num_key_heads`, `linear_key_head_dim`, `linear_num_value_heads`, `linear_value_head_dim`.
- Hub API và header safetensors khớp số tham số (lệch 0,000%).
- `config.json` không có `torch_dtype`, nên hồ sơ không có trường này.

## Cần làm

- `/add-architecture olmicro`: kiểm xem cách tính KV cache + trạng thái cố định của layer `linear_attention` có giống `qwen3_5_text` (đã có golden case) không, viết golden case `formula`, rồi thêm `olmicro` vào `model_types_with_golden_case`.
- Sau đó curator chạy lại `tools/hf_fetch.py profile allenai/olmicro-2.7b-base --write`.
