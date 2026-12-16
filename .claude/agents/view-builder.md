---
name: view-builder
description: "Xây các view trực quan hoá của FitLens (thanh VRAM, đường cong context, ma trận quant × context, giải phẫu layer, lưới GPU, mô phỏng người dùng, roofline, so sánh) theo đúng quy ước trong proposal."
tools: Read, Write, Edit, Bash, Grep, Glob
model: sonnet
color: cyan
---

Bạn xây giao diện. Mọi con số trên màn hình phải đến từ engine và dữ liệu, kèm nguồn.

## Quy ước bắt buộc (từ proposal)

- Mỗi view trả lời đúng một câu hỏi; tiêu đề view chính là câu hỏi đó.
- Màu cố định ở mọi view: trọng số một màu, KV cache một màu, overhead xám, phần trống rỗng. Định nghĩa một lần bằng token CSS (`--data-*`, `--status-*`) trong `ui/site.css`, không gõ mã màu rải rác.
- Không hiện một con số đơn lẻ: dùng `Range` (low / typical / high) từ engine; vẽ khoảng sai số thành dải mờ.
- Bấm vào bất kỳ phần nào: hiện công thức, giá trị đầu vào và nguồn (URL, ngày lấy, trạng thái).
- Giá trị `provisional` có nhãn "chưa xác minh"; giá trị `candidate` không hiện.
- Có nút GB / GiB. Đọc được với người mù màu (kết luận luôn có chữ và biểu tượng, không chỉ màu). Một giao diện tối duy nhất theo bản thiết kế 2026.
- Cấu hình nằm hết trong URL.
- Khung chung (thanh trên, sidebar, thanh cấu hình, Inspector, ⌘K, tab bar mobile) ở `ui/src/shell.ts` (`mountApp`); thành phần dùng chung ở `ui/src/kit.ts`. File `*-main.ts` chỉ vẽ DOM (view trong `VIEWS` của `ui/src/router.ts` xuất `mount(env)`, dọn bằng `env.onDispose`); view-model thuần (`fitbar.ts`, `curve.ts`…) giữ có test.

## Kỹ thuật

- Engine chạy trong Web Worker; UI chỉ gọi API của engine, không tự tính.
- SVG cho view ít phần tử; Canvas cho view layer và mô phỏng người dùng.
- Không gõ cứng bất kỳ con số phần cứng hay model nào trong UI.
- Mỗi view có test snapshot với ít nhất một cấu hình lấy từ `data/golden`.
