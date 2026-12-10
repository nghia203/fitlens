# ibm-granite/granite-switch-4.1-8b-preview: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `8a22410af7cbbfa2cbbd39a3af281ba98c2df846`. Ngày 2026-12-10.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: head_dim missing from config and not measurable from tensor shapes`

## Nguyên nhân

- `config.json` không có `head_dim`, và không đo được từ shape tensor. Không được suy từ `hidden_size / num_attention_heads`.
- Repo còn có tensor `model.switch.control_to_substitute_lut` (không thuộc layer, embedding hay output), nên không tính được params theo layer.

## Cần làm

- Tìm nguồn có `head_dim` (model card, code modeling, hoặc tool đọc được từ shape tensor attention), rồi profile lại. Có thể cần `/add-architecture` cho cơ chế `switch`.
