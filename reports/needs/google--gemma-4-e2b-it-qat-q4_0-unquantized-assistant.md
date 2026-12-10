# google/gemma-4-E2B-it-qat-q4_0-unquantized-assistant: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `ebc7e1a211354561464cb82ed6d886792138dcb6`. Ngày 2026-12-10.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: every layer reuses KV (assistant/drafter model): its cache belongs to the target model, not standalone`

## Nguyên nhân

- Đây là model assistant/drafter (`Gemma4AssistantForCausalLM`, 4 layer) dùng lại KV của model đích, nên không có KV cache riêng. Engine chưa mô hình hoá model drafter đi kèm model đích (speculative decoding).

## Cần làm

- Quyết định có hỗ trợ drafter hay không (có thể qua `/add-architecture`), hoặc giữ ẩn. Các bản assistant khác của gemma-4 cùng tình trạng.
