# Qwen/WebWorld-32B — kẹt ở `candidate`

- Revision: `e7fceedc8713450842f9bc9b122c1759c40bcc5b`
- File: `data/models/qwen--webworld-32b.json` (status `candidate`)

## Blocker

```
BLOCKER: header params 32762123264 vs Hub API 676864 differ by 4840181.54%
```

## Nguyên nhân

Số tham số đọc từ header safetensors (32 762 123 264) là đúng cho model 32B. Trường `safetensors` của Hub API (`/api/models/Qwen/WebWorld-32B`, ngày 2026-12-08) tự mâu thuẫn:

```
{"parameters": {"BF16": 32762123264}, "total": 676864}
```

`parameters.BF16` khớp với header, còn `total` = 676 864 là sai, có lẽ do Hub tính metadata lỗi. `hf_fetch.py` so header với `total` nên báo blocker.

## Việc cần làm (không sửa dữ liệu bằng tay)

- Chờ Hub tính lại `total` rồi chạy lại `hf_fetch.py profile Qwen/WebWorld-32B --write`, hoặc
- người duyệt quyết định có cho `hf_fetch.py` so với tổng `parameters` theo dtype khi `total` không khớp với tổng đó hay không (thay đổi tool, ngoài phạm vi curator).

## Đã xử lý (2026-12-10)

`hf_fetch.py` giờ so header với tổng `parameters` theo dtype của Hub thay vì `total`. Trên mọi model không deprecated, chỉ WebWorld-32B đổi kết quả; NVFP4 vốn đã dùng tổng này, Nemotron-3-Super lệch 20 992 tham số (< 1%). Profile lại cùng revision, `tools/verify_hf.py`: `agree`, `tools/promote.py --by verify_hf`: `verified`.
