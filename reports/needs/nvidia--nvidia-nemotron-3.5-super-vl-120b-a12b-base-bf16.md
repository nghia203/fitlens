# nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Base-BF16: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `5d80455a9bf1305b898a1088f8824b02ba451c93`. Ngày 2026-12-10.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: nemotron_h: 88 block kinds for num_hidden_layers=None; not guessing the layer kinds`

## Nguyên nhân

- `model_type = nemotron_h`, kiến trúc `NemotronH_Omni_Reasoning_V3` (đa phương thức). Config không có `num_hidden_layers` ở nơi tool đọc; tool tìm thấy 88 loại block nhưng không có cơ sở để gán loại layer, nên không đoán.
- Không có số tham số theo layer: tensor `language_model.backbone.embeddings.weight` không thuộc nhóm layer, embedding hay output theo cách tool nhận diện (tên tensor lồng dưới `language_model.backbone`).

## Cần làm

- Kiểm tra cách `hf_fetch.py` đọc `nemotron_h` khi config nằm trong `llm_config`/`language_model` của model omni, hoặc chạy `/add-architecture nemotron_h`. Không sửa tay giá trị.

## Ghi chú

- `--write` tạo bản `candidate` thiếu `num_hidden_layers` nên không qua schema. Theo yêu cầu, không giữ file lỗi; đã xoá `data/models/nvidia--nvidia-nemotron-3.5-super-vl-120b-a12b-base-bf16.json`.
