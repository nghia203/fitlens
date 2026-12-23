# FitLens

Website trực quan hoá yêu cầu phần cứng khi self-host LLM: chọn model + phần cứng, thấy VRAM chia thế nào và thay đổi ra sao theo context, batch, precision. Proposal gốc: https://claude.ai/artifact/D7dPgrrR4RwjWhiasYzthD

## Cấu trúc

- `engine/` — công thức (TypeScript thuần, chạy trong Web Worker). `engine/supported.json` = kiến trúc đã hỗ trợ.
- `tools/refmodel.py` — bản cài đặt công thức thứ hai bằng Python, độc lập với engine. Hai bản phải khớp.
- `data/` — dữ liệu có nguồn: `hardware/`, `models/`, `runtimes/`, `quant/`, `benchmarks/`, `golden/`. Schema ở `data/schema/`, chính sách ở `data/policy/freshness.yaml`.
- `tools/` — validator, báo cáo độ tươi, diff guard, lấy dữ liệu Hugging Face, golden test, promote.
- `reports/` — `verification/` (kết quả data-verifier, commit cùng PR), `runs/`, `needs/`, `proposals/`.
- `web/` — giao diện (SvelteKit, Svelte 5, prerender ra trang tĩnh): trang chủ, 9 view, game "Vừa khít" (`game.html`) và trang cho công cụ tìm kiếm. Khung app ở `web/src/routes/(app)/+layout.svelte` (nav, thanh cấu hình, Inspector, ⌘K), trạng thái chung ở `web/src/lib/app.svelte.ts`, thành phần ở `web/src/lib/`, token màu và class trong `web/static/site.css`. Bản tiếng Anh của app và trang chủ ở `/en/` (cùng route, `web/src/hooks.ts`; chữ viết bằng `t(vi, en)` của `ui/src/i18n.ts`). Trang tìm kiếm: `web/src/routes/vram/…` và `en/vram/…` (40 model × 14 card, số lấy từ engine, không JS, hreflang hai chiều), `sitemap.xml`, `robots.txt`. Chi tiết: `web/README.md`. Deploy lên GitHub Pages khi merge vào `main` (`.github/workflows/pages.yml`).
- `ui/` — phần thuần của giao diện, có test (`ui/test/`): view-model từng view (`fitbar.ts`, `curve.ts`, `finder.ts` cho "Máy tôi chạy được gì"…), `nav.ts` (mang cấu hình sang view khác), `seo.ts` (nội dung trang tìm kiếm), `gguf.ts` (đọc header file GGUF trên máy người dùng), `commands.ts` (lệnh chạy llama.cpp/Ollama/vLLM), `runlog.ts` (đọc log khởi động để so với dự đoán), `game.ts` (luật và bộ bài của game), `kit.ts`, worker. Không có DOM.

## Lệnh

- `npm test` — test engine và view-model (Node ≥ 22.18 chạy thẳng file .ts)
- `npm run dev` — build `web/static/data.json` rồi chạy giao diện local; `npm run build` — build cả site (kể cả trang tìm kiếm) vào `web/build/`. Lần đầu: `npm ci --prefix web`
- `npm run typecheck` — tsc cho engine + svelte-check cho `web/`
- `uv run python3 tools/validate_data.py [--changed]` — schema + nguồn + khoảng hợp lý
- `uv run python3 tools/accuracy.py [--baseline reports/accuracy-baseline.json]` — golden test, so TS với Python, áp cổng
- `uv run python3 tools/freshness_report.py` — độ tươi so với SLO
- `uv run python3 tools/diff_guard.py --base origin/main` — PR này được auto-merge hay cần người duyệt
- `uv run python3 tools/hf_fetch.py discover | profile <org/name> [--write]`
- `uv run python3 tools/verify_hf.py data/models/<slug>.json ...` — kiểm lại hồ sơ model không cần LLM, ghi `reports/verification/`
- `uv run python3 -m unittest discover tools/tests`

## Quy tắc dữ liệu (bắt buộc)

1. Mọi giá trị là một object `{value, unit, method, status, sources[]}`. Thiếu nguồn = không hợp lệ.
2. Vòng đời: `candidate` (ẩn) → `provisional` (hiện, nhãn "chưa xác minh") → `verified` → `deprecated`. Không xoá bản ghi; dùng `deprecated`.
3. **Không sửa giá trị `verified`.** Hook `guard_verified.py` sẽ chặn. Ghi đề xuất vào `reports/proposals/` để người duyệt.
4. Không ai tự đặt `verified` bằng tay. Dùng `tools/promote.py`, sau khi người kiểm ghi verdict `agree` (`tools/verify_hf.py` cho hồ sơ model, `data-verifier` cho nguồn web).
5. Không đoán: thiếu số thì `value: null` + `status: candidate` + `note`. Không suy `head_dim` từ `hidden_size / num_heads`.
6. Số có điều kiện của hãng ("with sparsity", "up to") ghi đúng trường và ghi chú điều kiện.
7. Nguồn cấm: xem `blocked_sources` trong policy (TechPowerUp chặn bot; không dùng proxy bên thứ ba).

## Quy tắc độ chính xác (bắt buộc)

- Đổi công thức: viết golden case `formula` trước, rồi sửa cả `engine/src` và `tools/refmodel.py`. Xem agent `engine-engineer`.
- Không đổi `expected` của golden case `verified` để test xanh.
- Cổng (trong policy): sai số bộ nhớ trung vị ≤ 10%, không ca nào > 25%, tốc độ trung vị ≤ 25%, TS và Python lệch ≤ 0,1%, không xấu đi quá 1 điểm % so với main.
- Hook `Stop` sẽ không cho kết thúc lượt khi dữ liệu hoặc engine đã đổi mà cổng đang trượt.

## Agent và lệnh

| Việc | Dùng |
| --- | --- |
| Cập nhật model / phần cứng / runtime | `/refresh-models`, `/refresh-hardware`, `/refresh-runtimes` |
| Kiểm chứng dữ liệu vừa đổi | `/verify-data` (hồ sơ model: script `tools/verify_hf.py`; nguồn web: agent `data-verifier`, model khác curator) |
| Model kẹt vì engine chưa hỗ trợ | `/add-architecture <model_type>` |
| Tình trạng độ chính xác và độ tươi | `/data-health` |
| Làm giao diện | `/build-view <1-8>` |

## Quy ước code

- Engine: hàm thuần, không I/O, không import UI. Mọi kết quả cho người dùng là `Range {low, typical, high}`.
- Python tools: stdlib + `pyyaml` + `jsonschema`. Ngưỡng đọc từ policy, không hard-code.
- Văn bản cho người dùng và tài liệu: tiếng Việt. Tên trường, code, commit: tiếng Anh. Ghi chú (`note`) trong dữ liệu viết tiếng Việt, bản tiếng Anh cho `/en/` nằm ở `ui/src/data-en.json`; `tools/build_ui_data.py` liệt kê câu còn thiếu.
