# web/ — bản thử SvelteKit (bước 0)

Bản thử để quyết định có chuyển giao diện sang SvelteKit hay không. Site thật vẫn là `ui/`; thư mục này không được deploy.

Chạy: `npm install`, rồi `npm run dev` (cần `ui/dist/data.json`: chạy `npm run ui:data` ở thư mục gốc trước). `npm run check` kiểm kiểu, `npm run build` ra `build/`.

## Đã chuyển

- Khung: thanh trên (đổi GB/GiB), sidebar, thanh tab điện thoại, thanh cấu hình (model, phần cứng có tab và nhóm "Phổ biến", quant, context, KV) và bản sheet trên điện thoại.
- View `fit.html`: kết luận, thanh bộ nhớ, 4 thẻ. View `curve.html`: chỉ phần đầu (3 số context tối đa), chạy qua `ui/src/worker.ts`.
- Không chuyển: Inspector, ⌘K, "Cách để chạy vừa", tuỳ chọn nâng cao, 6 view còn lại, trang chủ, trang SEO, đa ngôn ngữ.

Logic không viết lại: `src/lib/core.ts` import thẳng `ui/src/fitbar.ts`, `kit.ts`, `curve.ts`, `engine/`. CSS dùng nguyên `ui/site.css` (cùng tên class).

## Kết quả đo (Chrome, localhost, 2026-12-16)

| | Site hiện tại | Bản thử |
| --- | --- | --- |
| Số trên `fit.html` (Qwen3.5-27B, RTX 4090, Q4_K_M, 32K) | 15.7 / 2.1 / 0.2 / 6.0 GB | giống hệt; sau khi đổi Q8_0 cũng giống hệt |
| JS chạy trên trang chính khi mở `fit.html` | 189 KB (62 KB gzip), đủ tính năng | 154 KB, thiếu Inspector, ⌘K, gợi ý; toàn bộ JS của bản thử 180 KB (70 KB gzip) |
| Bấm đổi quant tới khi số đổi | ~16 ms (qua worker) | ~12 ms (tính thẳng) |
| HTML có sẵn khung trước khi JS chạy | không | có (prerender) |
| URL `fit.html`, `curve.html` | — | giữ nguyên (route tên `fit.html`) |
| Chuyển view: hiệu ứng, giữ cấu hình, Back | có | có (`onNavigate` + View Transitions), không tải lại trang |

## Ghi chú cho lần chuyển thật

- SvelteKit 3 bỏ `$lib` và `svelte.config.js`: dùng `#lib/…` (`imports` trong `package.json`) và truyền cấu hình vào `sveltekit({...})` trong `vite.config.ts`.
- CSS cũ gắn với cấu trúc DOM cũ: `.configbar > [data-f]` cần `data-f` nằm ngay trên ô cấu hình. Bản thử đặt nó ở lớp bọc nên sheet điện thoại bị giãn; đã sửa. Mỗi view chuyển sang phải so ảnh với bản cũ.
- `data.json` (1,5 MB) không được nạp trong `load` (SvelteKit sẽ nhúng nó vào từng trang khi prerender); bản thử tải nó trong trình duyệt như hiện nay.
- `loadData` trong `ui/src/kit.ts` đặt mặc định bên trong hàm tải: bản thử chép lại 4 dòng đó. Khi chuyển thật nên tách thành một hàm dùng chung.
