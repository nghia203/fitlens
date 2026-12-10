# google/cellgemma-e4b: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `6212145e0131d3744171739ea5232afc6aaa7c76`. Ngày 2026-12-10.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: gemma4: global_head_dim missing (transformers defaults it to 512); not guessing`

## Nguyên nhân

- `config.json` không có `global_head_dim`. transformers dùng mặc định 512 nhưng giá trị này không đọc được từ file, nên không điền.

## Cần làm

- Người duyệt xác nhận `global_head_dim` từ nguồn của Google (model card hoặc modeling code đã ghim), rồi profile lại.
