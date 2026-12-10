# microsoft/Dayhoff-170M-GRS-SS-122000: blocker

Trạng thái hồ sơ: `candidate`. Ghim revision `6a8f5f8ec91c03896fe51c383c0d3746e92dd875`. Ngày 2026-12-10.

## Blocker (từ `tools/hf_fetch.py profile`)

- `BLOCKER: head_dim missing from config and not measurable from tensor shapes`

## Nguyên nhân

- `model_type = jamba` (hybrid attention + Mamba) không khai báo `head_dim` trong config, và tool không đo được từ shape tensor. Không được suy `head_dim = hidden_size / num_attention_heads`.

## Cần làm

- Cần nguồn đo được cho `head_dim` (ví dụ shape của q_proj/k_proj trong một layer attention, nếu tool bổ sung đọc được) hoặc xác nhận từ model card/code. Báo cho người duyệt nếu tool đọc sai.
