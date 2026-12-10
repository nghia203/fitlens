# Đề xuất: `params_language` của Gemma 4 12B tính nhầm 35 triệu tham số vision

Ngày: 2026-12-10 · Cần người duyệt (needs-human-review) · Chưa sửa giá trị `verified` nào.

## Quan sát

Gemma 4 12B (`gemma4_unified_text`) giữ bộ nhúng patch ảnh ở `model.vision_embedder.*` (11 tensor: `patch_dense`, `patch_ln1/2`, `pos_embedding`, `pos_norm`, tổng **35 175 744** tham số). `hf_fetch.py` và `verify_hf.py` chỉ nhận ra `vision_tower`, `embed_vision`... nên đã tính các tensor này vào `params_language`.

llama.cpp không đưa chúng vào GGUF ngôn ngữ: `TextModel.filter_tensors` bỏ mọi tên chứa `"vision_"` (c09e86b `conversion/base.py`); `Gemma4UnifiedVisionAudioModel` đưa `patch_dense` và `pos_embedding` vào mmproj (c09e86b `conversion/gemma.py`).

Tool đã được sửa trong PR này (thêm `vision_embedder` vào luật nhận diện vision, có test). Hai tool tính lại độc lập ở cùng revision ra cùng số.

## Giá trị đề xuất

| Hồ sơ | Trường | Hiện tại (verified) | Đề xuất | Chênh |
| --- | --- | --- | --- | --- |
| `google--gemma-4-12b-it` | `params_language` | 11 942 527 024 | **11 907 350 320** | −0,29% |
| `google--gemma-4-12b-it-qat-w4a16-ct` | `params_language` | 12 949 159 984 | **12 913 983 280** | −0,27% |

Ghi chú mới cho trường: `params_total minus vision-tower tensors (52378944, incl. vision_embedder.*) and MTP-head tensors mtp.* (0)`.

## Tác động

- Trọng số và view "có vừa không" của 12B giảm khoảng 0,29% (~67 MiB ở BF16, ~17 MiB ở Q4). Nhỏ, nhưng là sai số có hệ thống.
- Sau khi sửa, `gemma-4-12b-it` **chia được trọng số theo layer**. Trước đây chính tensor `vision_embedder` làm việc chia layer thất bại. Kết quả: 48 layer, embedding 1 006 632 960, output 3 840, tied. Bản QAT vẫn không chia được vì `lm_head.weight` mâu thuẫn với `tie_word_embeddings = true`.

## Cách áp dụng (sau khi duyệt)

1. Người duyệt sửa 2 giá trị `params_language` ở trên. Hook `guard_verified.py` chặn Claude sửa trường `verified`.
2. Chạy `uv run python3 tools/hf_fetch.py profile google/gemma-4-12b-it --write`. Lệnh này chỉ thêm các trường chia layer, không động vào trường cũ.
3. Chạy `uv run python3 tools/verify_hf.py data/models/google--gemma-4-12b-it.json data/models/google--gemma-4-12b-it-qat-w4a16-ct.json`, rồi `tools/promote.py`.

Nếu chỉ thêm trường chia layer mà giữ `params_language` cũ thì tổng các phần sẽ không khớp tổng ngôn ngữ, nên phải làm bước 1 trước.

## Lựa chọn

1. **Áp dụng** (đề xuất): cách đếm khớp đúng file GGUF mà llama.cpp tạo ra.
2. Giữ nguyên: sai số 0,3%, nhỏ hơn nhiều so với độ rộng khoảng trọng số (±7,4%), nhưng mỗi model unified mới sẽ lặp lại lỗi này.

## Đã áp dụng (2026-12-10)

- Người duyệt sửa 2 giá trị `params_language` (commit 8f892aa, 535529a).
- `gemma-4-12b-it` được profile lại: chỉ thêm các trường chia layer (48 layer, embedding 1 006 632 960, output 3 840), không đổi trường cũ.
- `verify_hf` trả `agree` cho cả 2 hồ sơ, đã promote.
- Còn lại: ghi chú (`note`) của `params_language` vẫn ghi số vision cũ (17203200). Đây là chữ, không phải giá trị; sửa khi có dịp.
