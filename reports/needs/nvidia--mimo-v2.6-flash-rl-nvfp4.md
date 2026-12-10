# nvidia/MiMo-V2.6-Flash-RL-NVFP4: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `a8e51405a16b441ff0a08ef272ec6256d6ac822a`. Ngày 2026-12-10.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: packed dtypes ['U8'] in headers: element count is not the parameter count`
- `BLOCKER: header params 177027036192 vs Hub API 157922700672 differ by 12.10%`

## Nguyên nhân

- Checkpoint NVFP4 đóng gói nhiều giá trị vào một byte (U8), nên số phần tử trong header safetensors không bằng số tham số. Tổng theo header lệch 12,10% so với Hub API. Ngoài ra có tensor `audio_encoder.*` không thuộc layer/embedding/output.

## Cần làm

- Cần cách tính số tham số cho NVFP4 (packed U8 + scale), hoặc dùng bản BF16 gốc của model để lấy số tham số. Không sửa giá trị bằng tay.
