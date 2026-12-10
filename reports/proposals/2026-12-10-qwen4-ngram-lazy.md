# Đề xuất: `params_language` và `params_active` của Qwen4 / Qwen3.8 tính cả bảng n-gram mà llama.cpp không nạp

Ngày: 2026-12-10 · Cần người duyệt (needs-human-review) · Chưa sửa giá trị `verified` nào.

## Quan sát

Qwen4-35B-A3B và Qwen3.8-Flash-Next (`qwen4_moe_text` / `qwen4_exp_text`, llama.cpp arch `qwen4exp`) có bảng băm n-gram PLE ở một layer: `model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_K.weight`. Bảng lớn: **20 480 458 752** tham số ở Qwen4-35B-A3B, **51 200 245 760** ở Qwen3.8-Flash-Next.

llama.cpp không nạp bảng này vào RAM/VRAM. Converter gộp các shard thành một `per_layer_token_embd` (74e7f44 `conversion/qwen4exp.py`, "only the shard names, so the table itself is never held"). Loader tạo tensor với cờ `TENSOR_READ_LAZY` (74e7f44 `src/models/qwen4exp.cpp` L217-218), giống bảng Engram của DeepSeek-V4.1 mà tool đã loại ra từ trước. Với mmap mặc định (`--lazy auto`), bảng nằm trên đĩa và mỗi token chỉ đọc vài hàng.

`hf_fetch.py` và `verify_hf.py` chưa nhận ra các shard này, nên đã tính chúng vào `params_language` và vào phần "luôn active" của `params_active`.

Hệ quả: tên "35B-A3B" khớp với số mới (35,0 tỷ / 4,36 tỷ), không khớp số cũ (55,5 tỷ / 24,8 tỷ).

## Sửa tool (trong PR này, có test)

- `LAZY_TENSOR` (`hf_fetch.py`) và `tensor_group` (`verify_hf.py`) nhận thêm `*.ngram_embedding.shard_K.weight`.
- `model.language_model.hyper_connection_mixer.*` (bộ trộn hyper-connection cuối, thay cho final norm) được xếp vào layer output: llama.cpp tạo nó thành `output_hc_norm/_down/_up` với `LLM_TENSOR_LAYER_OUTPUT` (74e7f44 `src/llama-arch.cpp` L1064-1066). Nhờ đó 4 model này chia được trọng số theo layer.

Đã chạy lại cả hai tool ở cùng revision đang ghim: `verify_hf` ra `agree` cho cả 4 hồ sơ, mọi trường đều khớp, gồm `params_per_layer`, `params_embedding` và `params_output`.

## Giá trị đề xuất

| Hồ sơ | Trường | Hiện tại (verified) | Đề xuất | Chênh |
| --- | --- | --- | --- | --- |
| `qwen--qwen4-35b-a3b` | `params_language` | 55 518 065 827 | **35 037 607 075** | −36,9% |
| `qwen--qwen4-35b-a3b` | `params_active` | 24 837 499 539 | **4 357 040 787** | −82,5% |
| `qwen--qwen4-35b-a3b-fp8` | `params_language` | 55 520 031 908 | **35 039 573 156** | −36,9% |
| `qwen--qwen4-35b-a3b-fp8` | `params_active` | 24 837 562 516 | **4 357 103 764** | −82,5% |
| `qwen--qwen3.8-flash-next` | `params_language` | 176 943 899 555 | **125 743 653 795** | −28,9% |
| `qwen--qwen3.8-flash-next` | `params_active` | 59 095 891 859 | **7 895 646 099** | −86,6% |
| `qwen--qwen3.8-flash-next-fp8` | `params_language` | 176 951 272 356 | **125 751 026 596** | −28,9% |
| `qwen--qwen3.8-flash-next-fp8` | `params_active` | 59 096 038 860 | **7 895 793 100** | −86,6% |

`params_total` giữ nguyên.

## Tác động

- Trọng số trong view "có vừa không" của 4 model này giảm 29–37% (ví dụ Qwen4-35B-A3B ở Q4: khoảng 10 GiB).
- Ước lượng tốc độ decode dựa trên `params_active`, nên đang thấp hơn thực tế nhiều lần. Sau khi sửa sẽ tăng khoảng 5–7 lần.
- Có thêm `params_per_layer`, `params_embedding`, `params_output`: view chia GPU/CPU dùng được cho 4 model.

## Cách áp dụng (sau khi duyệt)

1. Người duyệt chạy `FITLENS_ALLOW_VERIFIED_EDIT=1 claude` và sửa 8 giá trị ở trên, kèm ghi chú mới. Hoặc đổi các trường đó về `provisional` rồi để tool ghi lại.
2. Với từng repo, chạy `uv run python3 tools/hf_fetch.py profile <repo> --write` để thêm các trường chia layer.
3. Chạy `uv run python3 tools/verify_hf.py data/models/qwen--qwen4-35b-a3b*.json data/models/qwen--qwen3.8-flash-next*.json`, rồi `tools/promote.py`.

Phải làm bước 1 trước. Nếu chỉ thêm trường chia layer mà giữ `params_language` cũ, tổng các phần sẽ lệch tổng ngôn ngữ đúng bằng kích thước bảng n-gram.

## Lựa chọn

1. **Áp dụng** (đề xuất): khớp với cách llama.cpp nạp model, và nhất quán với cách đã xử lý Engram của DeepSeek-V4.1.
2. Giữ nguyên: trang tiếp tục báo dư 20–51 tỷ tham số trọng số và báo tốc độ thấp hơn thực tế nhiều lần cho 4 model.

Giả định (đã ghi trong code): mmap mặc định. Nếu chạy với `--no-mmap` hoặc `--lazy off`, llama.cpp nạp cả bảng vào RAM (không phải VRAM).

## Đã áp dụng (2026-12-10)

Người duyệt cho phép Claude sửa 8 giá trị. Cách làm: xoá `params_language` và `params_active` khỏi 4 hồ sơ, rồi ghi lại bằng `hf_fetch.py profile --write` ở cùng revision (thêm cả `params_per_layer`, `params_embedding`, `params_output`). `verify_hf` ra agree cho cả 4, đã chạy `promote.py`. Giá trị mới khớp đúng bảng trên.
