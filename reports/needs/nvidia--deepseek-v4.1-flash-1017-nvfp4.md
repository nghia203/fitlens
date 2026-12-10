# nvidia/DeepSeek-V4.1-Flash-1017-NVFP4

Trạng thái: candidate (ẩn). Revision: 3ae9c0d3fbbea5370bd06e679d22044db15883f1

Blocker từ `tools/hf_fetch.py profile`:

- packed dtypes ['U8'] trong header: số phần tử không phải số tham số.
- Tham số theo header 427081446354 lệch Hub API 664898390994 (35,77%).

Cần: cách đếm tham số cho NVFP4 của kiến trúc deepseek_v41 (sửa tool, không sửa giá trị tay).
