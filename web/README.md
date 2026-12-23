# web/ — giao diện FitLens (SvelteKit, Svelte 5)

Toàn bộ site: trang chủ, 9 view, game "Vừa khít" và các trang cho công cụ tìm kiếm. Build ra trang tĩnh (`adapter-static`, mọi trang prerender) và deploy lên GitHub Pages bằng `.github/workflows/pages.yml`.

Chạy từ thư mục gốc repo: `npm run dev` (build `static/data.json` rồi mở server phát triển), `npm run build` (ra `web/build/`), `npm run typecheck` (tsc + svelte-check). Lần đầu: `npm ci --prefix web`.

## Cấu trúc

- `src/routes/+layout.svelte` — chung cho mọi trang có JS: tải `data.json` một lần, cấu hình lưu trong sessionStorage, thanh địa chỉ luôn gọn (query đi kèm liên kết được đọc rồi bỏ).
- `src/routes/+page.svelte` — trang chủ.
- `src/routes/(app)/` — khung app (thanh trên, sidebar, thanh cấu hình, Inspector, ⌘K, tab bar điện thoại) và 9 view; route tên `fit.html`… nên URL giữ nguyên.
- `src/routes/(app)/game.html/` — game "Vừa khít", nằm trong khung app nhưng không đọc hay đổi cấu hình. Luật, bộ bài và các máy chơi mẫu ở `ui/src/game.ts`: dung lượng mỗi lá tính bằng engine từ `data.json`, bài của ngày sinh từ ngày địa phương của người chơi. Danh sách model trong bộ bài là cố định, để thêm model vào dữ liệu không làm đổi bài giữa ngày. Ván của ngày lưu ở localStorage (`fitlens:game`).
- `src/routes/vram/`, `src/routes/en/vram/` — trang cho công cụ tìm kiếm, không có JS (`csr = false`): `vram/<model>/<card>.html` (40 model × 14 card) và danh mục, tiếng Việt và tiếng Anh (hreflang hai chiều). `sitemap.xml`, `robots.txt` cũng là route.
- **Hai ngôn ngữ:** app và trang chủ tiếng Anh nằm dưới `/en/` (`/en/fit.html`…) và dùng chung route với bản tiếng Việt: `src/hooks.ts` (`reroute`) bỏ `/en` trước khi chọn route, layout gốc đặt ngôn ngữ theo URL trước khi vẽ. Mọi chữ hiển thị viết bằng `t("tiếng Việt", "English")` (`ui/src/i18n.ts`) và chỉ được gọi lúc vẽ: hằng chữ là hàm (`TITLE()`, `PAGES()`…), không phải giá trị tính lúc import. Link nội bộ đi qua `path()` để giữ `/en/`; worker nhận ngôn ngữ trong mỗi yêu cầu. Nút đổi ngôn ngữ tải lại trang (cấu hình vẫn giữ trong sessionStorage). Ghi chú nguồn trong dữ liệu viết bằng tiếng Việt; bản tiếng Anh nằm ở `ui/src/data-en.json` (câu tiếng Việt → câu tiếng Anh), `tools/build_ui_data.py` đưa phần đang dùng vào `data.json` (`en`) và trang `/en/` thay chữ một lần khi tải (`localize`). Ghi chú mới chưa có bản dịch thì hiện tiếng Việt trên `/en/`; `npm run data` liệt kê chúng để thêm vào `data-en.json`.
- `src/lib/app.svelte.ts` — trạng thái chung: dữ liệu, cấu hình, Inspector, ⌘K, liên kết mang theo cấu hình (`hrefFor`).
- `src/lib/*.svelte` — thành phần (Picker, FitBar, Segmented, Inspector, ConfigBar…); `src/lib/seo/` — trang tìm kiếm.
- `static/` — `site.css` (token màu và mọi class), favicon, `og.png`, file xác minh Google; `data.json` do `tools/build_ui_data.py` ghi (gitignored).

Logic không nằm ở đây: công thức ở `engine/`, view-model thuần (có test) ở `ui/src/`, nhập qua `src/lib/core.ts` và `src/lib/vm.ts`. Worker: `ui/src/worker.ts`, `ui/src/matrix-worker.ts` (`src/lib/ask.ts`).

SvelteKit 3: không có `$lib` và `svelte.config.js`; dùng `#lib/…` (`imports` trong `package.json`), cấu hình nằm trong `sveltekit({...})` ở `vite.config.ts`.

## Kiểm tra (Chromium của Playwright (đặt `CHROME=/đường/dẫn/chrome` nếu không ở `~/.cache/ms-playwright`), chạy trên một bản build đang được phục vụ, ví dụ `python3 -m http.server 8771` trong `build/`)

- `node test/smoke.mjs <url>` — đi qua các thao tác chính: Inspector ở cả 9 view, ⌘K, đổi quant/GiB, tuỳ chọn nâng cao, sheet điện thoại, ô hỏi ở trang chủ, trang tìm kiếm không có script; không lỗi console.
- `node test/english.mjs <url>` — mở mọi trang dưới `/en/` (desktop và điện thoại) cùng Inspector, ⌘K, dropdown, sheet; báo lỗi nếu còn chữ tiếng Việt hiển thị (trừ chữ lấy từ `data.json`), link rời khỏi `/en/`, hoặc nút đổi ngôn ngữ không về đúng trang.
- `node test/flows.mjs <url> [thư mục] [no-preference]` — đi lại giữa trang chủ và app bằng link, sidebar, logo, Back/Forward (desktop và điện thoại); mỗi trang tới được phải giống hệt chính nó khi tải mới, mở ở đầu trang, không lỗi console. Bắt các lỗi chỉ xuất hiện khi chuyển trang trong trình duyệt (class của `body`, kết quả worker cũ). Thêm `no-preference` để chạy với hiệu ứng chuyển trang bật.
- `node test/interact.mjs <url bản cũ> <url bản mới> [thư mục]` — cùng một chuỗi thao tác (dropdown, tab, ⌘K, tuỳ chọn nâng cao, ô trong bảng, sheet điện thoại…) trên hai bản build, so ảnh sau mỗi bước.
- `node test/shots.mjs <url> <thư mục>` rồi `node test/diff.mjs <thư mục a> <thư mục b>` — chụp mọi trang ở 1440 và 390 px và so điểm ảnh giữa hai bản; `node test/crop.mjs` cắt hai ảnh cạnh nhau để xem chỗ lệch.
