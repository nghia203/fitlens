---
name: refresh-models
description: "Đợt cập nhật dữ liệu model: tìm model mới trên Hugging Face, tạo hồ sơ, kiểm chứng độc lập, chạy cổng độ chính xác, rồi mở PR. Chạy hai tuần một lần (ngày 1 và 15) từ GitHub Actions hoặc tay khi cần."
argument-hint: "[org/name ...] (bỏ trống để tự tìm)"
disable-model-invocation: true
allowed-tools: Agent Bash(uv run python3 tools/*) Bash(git *) Bash(gh pr create *) Bash(gh pr view *) Bash(gh pr list *) Bash(date *) Read Write Edit Grep Glob WebFetch
---

Mục tiêu: model mới phổ biến lên `provisional` trong 24 giờ, không làm golden test xấu đi.

## 1. Chọn việc

- Nếu có tham số: chỉ xử lý `$ARGUMENTS`.
- Nếu không: chạy `uv run python3 tools/hf_fetch.py discover`. Lấy tối đa **20 repo** mỗi lượt theo thứ tự: repo trong `recheck` có `revision: pending` → repo mới → các repo `recheck` còn lại. Phần còn lại để lượt sau; ghi số lượng bị hoãn vào báo cáo.
- `parked` là repo đã có ghi chú `reports/needs/` nhưng chưa có hồ sơ (lượt trước đã kẹt ở blocker không tự gỡ được). Không xử lý lại, trừ khi `$ARGUMENTS` nêu tên (sau khi tool hoặc engine đã sửa). Ghi số lượng `parked` vào báo cáo.
- Repo bỏ qua vì lý do lâu dài (không có `config.json`, chỉ có GGUF, HTTP 403/404, kiến trúc engine chưa hỗ trợ mà không ghi được hồ sơ): viết `reports/needs/<slug>.md` nêu lý do để lượt sau gác lại. Lỗi tạm thời (hết thời gian chờ, lỗi mạng) thì không viết, để lượt sau thử lại.

## 2. Tạo hồ sơ

Giao từng nhóm (tối đa 5 repo một lần) cho subagent `model-curator`. Thu lại danh sách `{repo, status, blockers, file}`.

## 3. Kiểm chứng độc lập

Với mọi hồ sơ không phải `candidate`, chạy `uv run python3 tools/verify_hf.py data/models/<slug>.json ...`. Script ghi `reports/verification/models--<slug>.json` bằng mã độc lập với `hf_fetch.py`. Chỉ giao cho `data-verifier` các hồ sơ script trả `partial`.

- `agree` → chạy `uv run python3 tools/promote.py data/models/<slug>.json --by verify_hf`.
- `disagree` / `partial` → để nguyên `provisional`, ghi vào báo cáo.

## 4. Cổng

Trước tiên, bản tiếng Anh của ghi chú: chạy `uv run python3 tools/build_ui_data.py`. Nếu nó liệt kê câu tiếng Việt chưa có bản tiếng Anh (ghi chú mới hoặc vừa sửa của bản ghi đang hiện), thêm từng câu vào `ui/src/data-en.json`: khoá là đúng nguyên câu tiếng Việt, giá trị là bản dịch, giữ nguyên mọi con số, đơn vị và câu trích tiếng Anh của hãng. Câu vừa sửa thì xoá dòng của câu cũ. Chạy lại tới khi không còn câu nào.

```
uv run python3 tools/validate_data.py --changed
uv run python3 tools/accuracy.py --baseline reports/accuracy-baseline.json
uv run python3 tools/diff_guard.py --base origin/main
```

Nếu `validate_data` hoặc `accuracy` trượt: hoàn lại hồ sơ gây lỗi về `candidate` (hoặc bỏ thay đổi), ghi lý do, chạy lại. Không sửa ngưỡng để qua cổng.

## 5. Báo cáo và PR

Viết `reports/runs/<YYYY-MM-DD>-<HHMM>-models.md` (giờ UTC lúc bắt đầu, `date -u +%Y-%m-%d-%H%M`; nhiều lượt trong một ngày không được ghi đè nhau): số repo xử lý / hoãn, bảng `repo | trạng thái | lý do`, kết quả cổng, quyết định của diff guard.

Nếu biến môi trường `CI` là `true`:

```
git switch -c data/auto-models-$(date +%Y%m%d-%H%M)
git add data/models reports/verification reports/needs reports/runs ui/src/data-en.json
git commit -m "data(models): <n> mới, <m> cập nhật"
git push -u origin HEAD
gh pr create --title "data(models): cập nhật $(date +%Y-%m-%d)" --body-file reports/runs/<file>.md --label data-auto
```

Nếu không có thay đổi nào: không tạo PR. CI sẽ tự gắn nhãn `auto-merge-ok` hoặc `needs-human-review`.
