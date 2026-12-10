# Qwen/Qwen3.5-122B-A10B-GPTQ-Int4: blocker

Trạng thái hồ sơ: `candidate`. Ngày 2026-12-10.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: packed dtypes [I32] in headers: element count is not the parameter count`
- `BLOCKER: header params 24725190896 vs Hub API 125086497008 differ by 80.23%`

## Cần làm

Tool chưa giải được số tham số từ tensor GPTQ đóng gói I32. Cần hỗ trợ đếm tham số cho GPTQ trong `hf_fetch.py`, hoặc dùng hồ sơ của repo gốc không lượng tử hoá.
