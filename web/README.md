# web/ — giao diện FitLens (SvelteKit, Svelte 5)

Toàn bộ site: trang chủ, 8 view và các trang cho công cụ tìm kiếm. Build ra trang tĩnh (`adapter-static`, mọi trang prerender) và deploy lên GitHub Pages bằng `.github/workflows/pages.yml`.

Chạy từ thư mục gốc repo: `npm run dev` (build `static/data.json` rồi mở server phát triển), `npm run build` (ra `web/build/`), `npm run typecheck` (tsc + svelte-check). Lần đầu: `npm ci --prefix web`.

## Cấu trúc

- `src/routes/+layout.svelte` — chung cho mọi trang có JS: tải `data.json` một lần, cấu hình lưu trong sessionStorage, thanh địa chỉ luôn gọn (query đi kèm liên kết được đọc rồi bỏ).
- `src/routes/+page.svelte` — trang chủ.
- `src/routes/(app)/` — khung app (thanh trên, sidebar, thanh cấu hình, Inspector, ⌘K, tab bar điện thoại) và 8 view; route tên `fit.html`… nên URL giữ nguyên.
- `src/routes/vram/`, `src/routes/en/vram/` — trang cho công cụ tìm kiếm, không có JS (`csr = false`): `vram/<model>/<card>.html` (40 model × 14 card) và danh mục, tiếng Việt và tiếng Anh (hreflang hai chiều). `sitemap.xml`, `robots.txt` cũng là route.
- `src/lib/app.svelte.ts` — trạng thái chung: dữ liệu, cấu hình, Inspector, ⌘K, liên kết mang theo cấu hình (`hrefFor`).
- `src/lib/*.svelte` — thành phần (Picker, FitBar, Segmented, Inspector, ConfigBar…); `src/lib/seo/` — trang tìm kiếm.
- `static/` — `site.css` (token màu và mọi class), favicon, `og.png`, file xác minh Google; `data.json` do `tools/build_ui_data.py` ghi (gitignored).

Logic không nằm ở đây: công thức ở `engine/`, view-model thuần (có test) ở `ui/src/`, nhập qua `src/lib/core.ts` và `src/lib/vm.ts`. Worker: `ui/src/worker.ts`, `ui/src/matrix-worker.ts` (`src/lib/ask.ts`).

SvelteKit 3: không có `$lib` và `svelte.config.js`; dùng `#lib/…` (`imports` trong `package.json`), cấu hình nằm trong `sveltekit({...})` ở `vite.config.ts`.

## Kiểm tra (Chromium của Playwright, chạy trên một bản build đang được phục vụ, ví dụ `python3 -m http.server 8771` trong `build/`)

- `node test/smoke.mjs <url>` — đi qua các thao tác chính: Inspector ở cả 8 view, ⌘K, đổi quant/GiB, tuỳ chọn nâng cao, sheet điện thoại, ô hỏi ở trang chủ, trang tìm kiếm không có script; không lỗi console.
- `node test/flows.mjs <url> [thư mục] [no-preference]` — đi lại giữa trang chủ và app bằng link, sidebar, logo, Back/Forward (desktop và điện thoại); mỗi trang tới được phải giống hệt chính nó khi tải mới, mở ở đầu trang, không lỗi console. Bắt các lỗi chỉ xuất hiện khi chuyển trang trong trình duyệt (class của `body`, kết quả worker cũ). Thêm `no-preference` để chạy với hiệu ứng chuyển trang bật.
- `node test/interact.mjs <url bản cũ> <url bản mới> [thư mục]` — cùng một chuỗi thao tác (dropdown, tab, ⌘K, tuỳ chọn nâng cao, ô trong bảng, sheet điện thoại…) trên hai bản build, so ảnh sau mỗi bước.
- `node test/shots.mjs <url> <thư mục>` rồi `node test/diff.mjs <thư mục a> <thư mục b>` — chụp mọi trang ở 1440 và 390 px và so điểm ảnh giữa hai bản; `node test/crop.mjs` cắt hai ảnh cạnh nhau để xem chỗ lệch.
