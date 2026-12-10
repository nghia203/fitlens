---
name: refresh-hardware
description: "Đợt cập nhật phần cứng hai tuần một lần: tìm sản phẩm mới trên trang chính thức của hãng, lấp các trường còn candidate, kiểm chứng độc lập, mở PR. Không bao giờ tự nâng lên verified."
argument-hint: "[tên sản phẩm ...] (bỏ trống để tự tìm)"
disable-model-invocation: true
allowed-tools: Agent Bash(uv run python3 tools/*) Bash(git *) Bash(gh pr create *) Bash(gh pr view *) Bash(gh pr list *) Bash(date *) Read Write Edit Grep Glob WebFetch WebSearch
---

Mục tiêu: sản phẩm mới có hồ sơ `provisional` trong 7 ngày kể từ khi hãng đăng thông số; không giá trị `verified` nào bị đổi.

## 1. Danh sách việc

1. `uv run python3 tools/freshness_report.py --json` → các trường `candidate` quá hạn và trường `verified` cần xác minh lại.
2. Nếu có `$ARGUMENTS`: thêm các sản phẩm đó. Nếu không: tìm trên newsroom và trang sản phẩm của các domain trong `primary_sources` những GPU/chip ra mắt kể từ lần chạy trước (ngày trong `reports/runs/` mới nhất).

## 2. Thu thập

Giao cho subagent `hardware-curator` (tối đa 5 sản phẩm một lần).

## 3. Kiểm chứng

Giao **tất cả** hồ sơ đã đổi cho **một** subagent `data-verifier` trong một lần gọi (nó ghi một báo cáo cho mỗi hồ sơ); không mở một agent cho mỗi file. Hồ sơ có verdict khác `agree`: hạ các trường lệch về `candidate` và ghi lý do.

Trường `verified` cần xác minh lại: verifier mở lại nguồn. Khớp → cập nhật `retrieved_at` bằng một nguồn mới cùng URL (thêm, không thay). Không khớp → ghi `reports/proposals/<ngày>-<id>.md` cho người duyệt; không sửa giá trị.

## 4. Cổng, báo cáo, PR

Giống bước 4–5 của `/refresh-models`, với đường dẫn `data/hardware`, báo cáo `reports/runs/<YYYY-MM-DD>-<HHMM>-hardware.md`, nhánh `data/auto-hardware-…`. Ghi rõ trong báo cáo: trường nào dùng `derived`, trường nào thiếu băng thông, vì diff guard sẽ chuyển những PR này sang người duyệt.
