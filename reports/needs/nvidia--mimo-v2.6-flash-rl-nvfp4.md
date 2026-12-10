# nvidia/MiMo-V2.6-Flash-RL-NVFP4: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `a8e51405a16b441ff0a08ef272ec6256d6ac822a`. Cập nhật 2026-12-10.

## Đã giải quyết

- Đếm tham số NVFP4: header sau khi giải nén U8 có 310756382976 tham số, khớp Hub API (Hub đếm U8 theo byte, nhân 2 thì khớp 0,000%).

## Blocker còn lại

- Repo có tháp âm thanh `audio_encoder.*` (234912768 tham số, đã đo từ header) và `speech_embeddings.*` (chưa đo). `VISION_TENSOR` trong `tools/hf_fetch.py` chưa nhận hai tiền tố này, nên `params_language` (309039920320) đang tính cả chúng.
- Chưa có nguồn cho việc llama.cpp đưa hai phần này vào mmproj hay vào GGUF chính. Không đoán.

## Cần làm

- Đối chiếu bộ chuyển đổi MiMo-V2 trong llama.cpp (`conversion/`) ở một commit ghim: nếu `filter_tensors` bỏ `audio_encoder` và `speech_embeddings`, thêm chúng vào `VISION_TENSOR` (và phần tương ứng trong `tools/verify_hf.py`), rồi profile lại.
