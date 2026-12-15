# nvidia/Amazon-FMR-Ergo-NVFP4: blocker

Trạng thái hồ sơ: `candidate`. Revision `56a67cc68a0deeb2fb1e243f786dbfc63117822d`. Ngày 2026-12-15.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: packed dtypes ['U8'] in headers: element count is not the parameter count`
- `BLOCKER: MoE: cannot derive params_active (need num_experts_per_tok and routed-expert tensors)`

## Nguyên nhân

- Trọng số NVFP4 đóng gói vào U8, nên số phần tử trong header safetensors không bằng số tham số; tool không suy được `params_active`.
- Config có `num_experts` và `num_experts_per_tok` nhưng tool không tìm được tensor expert định tuyến để tách tham số active.

## Cần làm

- Sửa `tools/hf_fetch.py` để đọc dtype đóng gói (U8 = 2 giá trị FP4) và nhận tensor expert của `model_type = ergo`, hoặc dùng số tham số từ repo gốc (non-quantized). Sau đó profile lại.
