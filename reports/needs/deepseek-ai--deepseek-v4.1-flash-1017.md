# deepseek-ai/DeepSeek-V4.1-Flash-1017: blocker

Trạng thái hồ sơ: `candidate`. Revision ghim: `08c8657f02291e11b6f6b63e0e16014f8e748518`. Ngày 2026-12-07.

## Blocker do `tools/hf_fetch.py` báo

- `BLOCKER: packed dtypes ['I8'] in headers: element count is not the parameter count`
- `BLOCKER: header params 508182659298 vs Hub API 763205315794 differ by 33.41%`

## Nguyên nhân

1. Trọng số expert lưu dạng FP4 đóng gói trong tensor dtype `I8` (2 giá trị mỗi byte), kèm scale `F8_E8M0`. `count_params` chỉ nhân đôi với tensor tên `*_blocks` (kiểu MXFP4 của gpt-oss), nên đếm `I8` là 1 phần tử/byte. Vì vậy số tham số từ header và từ Hub API lệch nhau. Chưa giá trị `params_*` nào trong hồ sơ dùng được.
2. Lỗi tool (chưa có blocker riêng nhưng phải sửa trước khi lên `provisional`): `detect_attention` trả `mqa` chỉ vì `num_key_value_heads = 1` và không có `kv_lora_rank`. `config.json` của model_type `deepseek_v41_text` có `compress_ratios` (theo từng layer), `sliding_window = 128`, `index_head_dim = 128`, `index_topk = 512`. Đây là attention nén + thưa có indexer, không phải MQA chuẩn. Nếu chỉ sửa cách đếm FP4, tool sẽ cho hồ sơ lên `provisional` với `engine_supported = true` và engine sẽ tính KV cache sai.

## Cần làm

- Người sửa tool: đếm tensor `I8` đóng gói FP4 (theo `expert_dtype` / `quantization_config`) là 2 tham số mỗi byte; nhận diện `compress_ratios` là kiểu attention riêng (không phải `mqa`).
- `/add-architecture deepseek_v41_text`: engine-engineer viết golden case `formula` cho KV cache nén theo `compress_ratios` + cache indexer + cửa sổ trượt, sửa cả `engine/src` và `tools/refmodel.py`, rồi thêm vào `engine/supported.json`.
- Sau đó chạy lại `uv run python3 tools/hf_fetch.py profile deepseek-ai/DeepSeek-V4.1-Flash-1017 --write`.

## Cập nhật 2026-12-09

Engine đã hỗ trợ `deepseek_v41_text` (bộ nhớ KV theo nguồn llama.cpp @c09e86b, golden `provisional` suy từ mã nguồn, chưa có log đo thật). Hồ sơ vẫn `candidate` vì còn các lỗi đếm trọng số, cần sửa trước khi `--write`:

1. Bảng engram (`layers.{1,14}.engram.embed`, 196,6B tham số, 26% `params_language`) bị đếm như trọng số thường. llama.cpp nạp lazy, nên `params_active` (214,7B) và VRAM trọng số bị phóng đại; tốc độ decode ước lượng chậm khoảng 10 lần.
2. `params_language` lẫn vision tower (411,8M), aligner (73,4M) và `image_*`; converter loại các phần này.
3. Ghi chú `params_mtp` sai cho V4.1: đầu DSpark (14,2B) nằm ở GGUF `--dspark` riêng.
4. `params_per_layer` chưa sinh được (tensor `aligner.w1.bias` chưa được phân loại).

## Cập nhật 2026-12-09 (sửa cách đếm trọng số)

Hồ sơ lên `provisional`, `tools/verify_hf.py`: `agree`. Cả `tools/hf_fetch.py` và `tools/verify_hf.py` đều đã đổi theo llama.cpp @c09e86b:

1. Bảng engram (`*.engram.embed.weight`, 196 613 849 600 tham số) không còn nằm trong `params_language` và `params_active`. llama.cpp ghi bảng này thành `per_layer_token_embd` với cờ `TENSOR_READ_LAZY`. Ở chế độ mặc định `--lazy auto` (có mmap, tensor > 4 GiB), bảng nằm trên đĩa và được đọc từng hàng (`src/models/deepseek41.cpp`, `src/llama-model-loader.cpp` `lazy_read::add`). Kết quả: `params_language` 551,9B, `params_active` 18,1B (trước đó 214,7B). Hạn chế: nếu chạy `--no-mmap` hoặc `--lazy off`, bảng được nạp vào RAM, và trường hợp này chưa được mô hình hoá.
2. `vision.*`, `aligner.*` và `image_{start,end,newline}` được tính vào nhóm vision (đi vào mmproj; `conversion/deepseek.py` `filter_tensors`).
3. Ghi chú `params_mtp` nay nói rõ: DSpark là GGUF `--dspark` riêng (`conversion/deepseek41.py` `supports_mtp_export = False`).
4. `params_per_layer` / `params_embedding` / `params_output` đã sinh được, vì tool nhận được tên `embed.weight` / `head.weight` ở gốc.

Còn lại: chưa có log llama.cpp đo thật cho V4.1; golden `formula` V4.1 vẫn `provisional`. Kích thước trên đĩa của bảng engram chưa hiện ở UI.
