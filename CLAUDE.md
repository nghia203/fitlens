# FitLens

Website trực quan hoá yêu cầu phần cứng khi self-host LLM: chọn model + phần cứng, thấy VRAM chia thế nào và thay đổi ra sao theo context, batch, precision. Proposal gốc: https://claude.ai/artifact/D7dPgrrR4RwjWhiasYzthD

## Cấu trúc

- `engine/` — công thức (TypeScript thuần, chạy trong Web Worker). `engine/supported.json` = kiến trúc đã hỗ trợ.
- `tools/refmodel.py` — bản cài đặt công thức thứ hai bằng Python, độc lập với engine. Hai bản phải khớp.
- `data/` — dữ liệu có nguồn: `hardware/`, `models/`, `runtimes/`, `quant/`, `benchmarks/`, `golden/`. Schema ở `data/schema/`, chính sách ở `data/policy/freshness.yaml`.
- `tools/` — validator, báo cáo độ tươi, diff guard, lấy dữ liệu Hugging Face, golden test, promote.
- `reports/` — `verification/` (kết quả data-verifier, commit cùng PR), `runs/`, `needs/`, `proposals/`.
- `ui/` — giao diện: trang chủ + 8 trang view. Khung chung `ui/src/shell.ts` (nav, thanh cấu hình, Inspector, ⌘K), thành phần `ui/src/kit.ts`, token màu trong `ui/site.css`; `ui/src/nav.ts` mang cấu hình sang view khác. Các view là một app một trang: `ui/src/router.ts` (entry `app.ts`) giữ shell và dữ liệu, đổi view tại chỗ; view nằm trong `VIEWS` của router xuất `mount(env)` thay vì chạy ngay ở cấp module (cả 8 view); trang chủ vẫn là trang riêng. Trang cho công cụ tìm kiếm: `ui/src/seo.ts` (hàm thuần) + `ui/src/seo-build.ts` sinh `ui/seo/` (gitignored): `vram/index.html`, `vram/<model>/<hw>.html` (40 model × 14 card, số lấy từ engine) và bản tiếng Anh `en/vram/…` (hreflang hai chiều), `sitemap.xml`, `robots.txt`; workflow chạy `npm run ui:seo` sau `ui:build` và chép vào gốc site. Deploy lên GitHub Pages khi merge vào `main` (`.github/workflows/pages.yml`).

## Lệnh

- `npm test` — test engine (Node ≥ 22.18 chạy thẳng file .ts)
- `npm run ui:build` — build cả 8 view vào `ui/dist`; `npm run ui:dev` để chạy local
- `npm run ui:seo` — sinh trang tĩnh cho công cụ tìm kiếm vào `ui/seo/` (cần `ui/dist/data.json`, tức đã chạy `ui:build` hoặc `ui:data`)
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
- Văn bản cho người dùng và tài liệu: tiếng Việt. Tên trường, code, commit: tiếng Anh.
