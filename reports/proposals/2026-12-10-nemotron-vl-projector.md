# Đề xuất: `params_language` của Nemotron 3.5 Super VL tính cả bộ chiếu ảnh

Ngày: 2026-12-10 · Cần người duyệt (needs-human-review) · Chưa sửa giá trị `verified` nào.

## Quan sát

Ba bản NVIDIA-Nemotron-3.5-Super-VL-120B-A12B (BF16, Base-BF16, NVFP4) để bộ chiếu ảnh ở cấp gốc: `mlp1.*` và `vision_projector.vision_final_layernorm.*`, tổng **188 751 360** tham số. `hf_fetch.py` và `verify_hf.py` chưa nhận ra hai tiền tố này nên đã tính chúng vào `params_language`.

llama.cpp đưa cả hai vào mmproj, không vào GGUF ngôn ngữ (a4e4ef8 `conversion/nemotron.py`: L197 mmproj nhận `mlp1.`, L301 `vision_projector.vision_final_layernorm.`). GGUF ngôn ngữ bỏ tiền tố `language_model.` (L519-520) và đặt `backbone.embeddings` làm embedding token, `backbone.norm_f` làm final norm (a4e4ef8 `gguf-py/gguf/tensor_mapping.py` L26, L114).

## Sửa tool (trong PR này, có test)

- `VISION_TENSOR` / `tensor_group` nhận thêm `mlp1.*`, `vision_projector.*`, `sound_encoder.*` và `sound_projection.*` ở cấp gốc.
- `backbone.embeddings.weight` được xếp vào embedding, `backbone.norm_f.weight` vào output, có hoặc không có tiền tố `language_model.`. Nhờ đó mọi hồ sơ Nemotron chia được trọng số theo layer.

Đã chạy lại cả hai tool ở cùng revision đang ghim: `verify_hf` ra `agree` cho cả ba hồ sơ VL.

## Giá trị đề xuất

| Hồ sơ | Trường | Hiện tại (verified) | Đề xuất | Chênh |
| --- | --- | --- | --- | --- |
| `nvidia--nvidia-nemotron-3.5-super-vl-120b-a12b-bf16` | `params_language` | 123 799 784 448 | **123 611 033 088** | −0,15% |
| `nvidia--nvidia-nemotron-3.5-super-vl-120b-a12b-base-bf16` | `params_language` | 123 799 784 448 | **123 611 033 088** | −0,15% |
| `nvidia--nvidia-nemotron-3.5-super-vl-120b-a12b-nvfp4` | `params_language` | 123 799 784 450 | **123 611 033 090** | −0,15% |

Thêm mới: `params_per_layer`, `params_embedding`, `params_output`. Không trường nào khác đổi.

## Tác động

- Trọng số giảm 0,15%, khoảng 350 MiB ở BF16. Sai số nhỏ, nhưng có hệ thống.
- View chia GPU/CPU dùng được cho 3 model này.

## Cách áp dụng (sau khi duyệt)

Làm giống `2026-12-10-glm53-nextn-mtp.md`:

1. Xoá `params_language` khỏi 3 hồ sơ.
2. Chạy `hf_fetch.py profile <repo> --write` ở cùng revision.
3. Chạy `verify_hf.py`, rồi `promote.py`.

Phải làm bước 1 trước. Nếu chỉ thêm trường chia layer mà giữ `params_language` cũ, tổng các phần sẽ lệch đúng 188 751 360.

## Đã áp dụng (2026-12-10)

Người duyệt cho phép Claude sửa 3 giá trị. Cách làm: xoá `params_language` khỏi 3 hồ sơ, rồi ghi lại bằng `hf_fetch.py profile --write` ở cùng revision. `verify_hf` ra agree cho cả 3, đã chạy `promote.py`. Giá trị mới khớp đúng bảng trên.
