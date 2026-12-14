# Đề xuất: ca tốc độ RTX 2060 SUPER lệch 42%

Ngày: 2026-12-09 · Cần người duyệt (needs-human-review) · Chưa sửa dữ liệu nào.

## Quan sát

`speed-rtx-2060-super-llama2-7b-q4-0-tg` (verified) có sai số leave-one-out 42,1%, cao nhất trong 96 ca tốc độ verified (trung vị 4,09%). Policy chỉ giới hạn trung vị tốc độ (≤ 25%), không giới hạn từng ca, nên cổng xanh. Nhưng một ca lệch 42% sẽ kéo trung vị lên nếu có thêm nhiều ca tương tự.

Phần trăm băng thông đỉnh mà llama.cpp đọc được khi decode (tg128 × 3,56 GiB ÷ băng thông), cùng workload Llama-2-7B Q4_0, không FA:

| Card | Băng thông | tg128 (t/s) | Build | Tỉ lệ |
| --- | --- | --- | --- | --- |
| RTX 2060 SUPER | 448 GB/s | 60,04 | b6075 | **51%** |
| RTX A4000 | 448 GB/s | 83,77 | b6183 | 72% |
| RTX 2080 Ti | 616 GB/s | 107,51 | b6060 | 67% |
| RTX 3080 10GB | 760 GB/s | 139,65 | b6060 | 70% |
| RTX 4090 | 1008 GB/s | 186,21 | b6098 | 71% |

Các card NVIDIA khác nằm trong 65–86%. 2060 SUPER là ngoại lai duy nhất.

Cùng discussion #15013 còn một bình luận cho **RTX 2070 SUPER** (cùng GDDR6 14 Gbps 256-bit = 448 GB/s, cùng kiến trúc Turing cc 7.5): **88,06 t/s** (build b6756). Cùng bộ nhớ, cùng kiến trúc, nhanh hơn 47%. Build mới hơn nhanh hơn vài phần trăm, không giải thích được 47%. Bình luận gốc của 2060 SUPER không ghi chú gì (không nói power limit, laptop, GPU dùng chung màn hình). Nên khả năng cao đây là điều kiện đo riêng của người đăng, không phải đặc tính của chip.

## Tác động lên fit

Fit dùng Theil-Sen nên chống ngoại lai. Bỏ mẫu này (đã thử tạm thời, đã khôi phục file) thì các ca NVIDIA khác đổi tối đa ±4,8 điểm %: RTX 2000 Ada 21,0 → 17,3, RTX 2080 Ti 4,0 → 8,8, các ca còn lại thay đổi dưới 2,5 điểm. Ngoại lai chủ yếu làm sai đúng ca của nó, ít làm lệch fit của card khác.

## Lựa chọn cho người duyệt

1. **Giữ nguyên** (đề xuất): sai số 42% phản ánh thật độ không chắc chắn của một lần đo cộng đồng; trung vị tốc độ vẫn 4,09%, xa ngưỡng 25%.
2. Chuyển ca sang `deprecated` kèm lý do "lần đo lệch so với RTX 2070 SUPER cùng băng thông". Mất một điểm dữ liệu NVIDIA.
3. Thêm RTX 2070 SUPER làm điểm đối chứng. Chưa làm được trong cùng nhóm fit: build b6756 cách b6060–b6195 hơn 500, vượt `pool_builds_within` 150, nên sẽ thành nhóm fit riêng chỉ có một mẫu.

Không có hành động nào cần làm gấp.

## Đã áp dụng (2026-12-14)

Người duyệt chọn phương án 1: giữ nguyên. Không đổi dữ liệu nào; `speed-rtx-2060-super-llama2-7b-q4-0-tg` vẫn `verified`.
