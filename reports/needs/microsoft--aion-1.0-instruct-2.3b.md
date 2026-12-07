# microsoft/Aion-1.0-Instruct-2.3B: blocker

Trạng thái hồ sơ: `candidate` (`data/models/microsoft--aion-1.0-instruct-2.3b.json`, revision `c29e95f3e7ad3df7f539aba7c362d3f654091563`). Cập nhật 2026-12-07.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: engine does not support attention=hybrid for model_type=aion_instruct`
- Attention `hybrid` có trong `engine/supported.json`, nhưng `aion_instruct` chưa có golden case trong `model_types_with_golden_case`, nên tool không cho lên `provisional`.

## Kiến trúc đọc được từ config

- `layer_types`: 21 `sliding_attention` + 7 `full_attention` (28 layer), `sliding_window` = 2048 token. Không có layer linear attention.
- Hub API và header safetensors khớp số tham số (lệch 0,000%).

## Cần làm

- `/add-architecture aion_instruct`: viết golden case `formula` cho KV cache sliding/full xen kẽ (layer sliding chỉ giữ tối đa 2048 token), kiểm cả engine lẫn `tools/refmodel.py`, rồi thêm `aion_instruct` vào `model_types_with_golden_case`.
- Sau đó curator chạy lại `tools/hf_fetch.py profile microsoft/Aion-1.0-Instruct-2.3B --write`.
