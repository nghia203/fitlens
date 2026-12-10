# nvidia/NV-Reason-PathWSI: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `948617198aa4b21fc94dbfefb40ecac48273c087`. Ngày 2026-12-10.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: no safetensors headers found`

## Nguyên nhân

- Repo không có safetensors header đọc được, nên không đếm được params và không đo được kích thước tensor. Config có layer xen kẽ `linear_attention` / `full_attention`.

## Cần làm

- Kiểm tra repo có trọng số định dạng khác (GGUF, bin) hoặc chưa upload trọng số; profile lại khi có safetensors.
