# Đề xuất: `params_language` của GLM-5.3 Flash tính cả khối NextN (MTP)

Ngày: 2026-12-10 · Cần người duyệt (needs-human-review).

## Quan sát

GLM-5.3 Flash (`glm5_next_text`, `num_hidden_layers` 45, `num_nextn_predict_layers` 1) lưu khối dự đoán nhiều token (NextN/MTP) dưới dạng `model.language_model.layers.45.*`, không phải `mtp.*`. `hf_fetch.py` và `verify_hf.py` chỉ nhận `mtp.*`, nên đã tính khối này vào `params_language`. Cũng vì vậy việc chia trọng số theo layer thất bại với lỗi "beyond num_hidden_layers=45".

llama.cpp coi mọi layer có chỉ số ≥ `n_layer` là NextN (1579b02 `src/models/glm5-next.cpp` L79-80: `is_nextn = i >= n_layer`, tạo với `mtp_flags`). Converter cũng tách chúng như MTP (1579b02 `conversion/glm.py` L262-269, `skip_mtp`).

## Sửa tool (có test)

- `hf_fetch.py`: thêm `is_mtp(name, nextn_from)`. Khi config có `num_nextn_predict_layers` > 0, mọi `layers.N` với N ≥ `num_hidden_layers` được tính là MTP. Không có NextN thì một layer vượt số lượng vẫn là lỗi.
- `verify_hf.py`: `tensor_group(name, nextn_from)` làm việc tương tự, cài độc lập.

Đã chạy lại cả hai tool ở cùng revision đang ghim: `verify_hf` ra `agree` cho cả hai hồ sơ.

## Giá trị đề xuất

| Hồ sơ | Trường | Hiện tại (verified) | Đề xuất | Chênh |
| --- | --- | --- | --- | --- |
| `zai-org--glm-5.3-flash` | `params_language` | 320 778 593 630 | **313 345 551 166** | −2,3% |
| `nvidia--glm-5.3-flash-nvfp4` | `params_language` | 320 759 404 382 | **313 326 811 966** | −2,3% |

Thêm mới: `params_mtp` (7 433 042 464 / 7 432 592 416), `params_per_layer`, `params_embedding`, `params_output`. `params_total` và `params_active` không đổi.

## Tác động

- Trọng số trong view "có vừa không" giảm 2,3%, khoảng 3,5 GiB ở Q4 hoặc 14 GiB ở BF16.
- View chia GPU/CPU dùng được cho 2 model này.

## Đã áp dụng (2026-12-10)

Người duyệt cho phép Claude sửa 2 giá trị. Cách làm: xoá `params_language` khỏi 2 hồ sơ, rồi ghi lại bằng `hf_fetch.py profile --write` ở cùng revision. `verify_hf` ra agree, đã chạy `promote.py`.
