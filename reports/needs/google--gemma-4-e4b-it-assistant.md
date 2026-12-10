# google/gemma-4-E4B-it-assistant: blocker

Trạng thái hồ sơ: `candidate`. Ngày 2026-12-10.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: every layer reuses KV (assistant/drafter model): its cache belongs to the target model, not standalone`

## Cần làm

Model drafter (speculative decoding), KV thuộc model đích. Cần cách mô hình hoá drafter riêng trong engine.
