# nvidia/Nemotron-3.5-Parse: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `b2df0e5fcedd292f502e92255d5d3db5b8070685`. Ngày 2026-12-10.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: header params 720126456 vs Hub API 630800504 differ by 14.16%`

## Nguyên nhân

- `model_type = nemotron_parse` (`RadioMBartPrefixForCausalLM`) là model phân tích tài liệu có bộ mã hoá ảnh (RADIO) và decoder kiểu mBART, không phải LLM thuần decoder. Số tham số đọc từ header safetensors lệch 14,16% so với Hub API, nên chưa tin được.
- Không sửa giá trị để vượt blocker.

## Cần làm

- Người duyệt xác định cách tính tham số đúng cho model encoder-decoder này, hoặc `/add-architecture nemotron_parse`, rồi profile lại.
