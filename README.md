# FitLens — harness phát triển với Claude Code

Repo này là bộ khung để Claude Code phát triển FitLens (website trực quan hoá yêu cầu phần cứng khi self-host LLM) và **giữ dữ liệu model, phần cứng luôn mới mà không đánh đổi độ chính xác**. Proposal: https://claude.ai/artifact/D7dPgrrR4RwjWhiasYzthD

## Harness gồm những gì

| Thành phần | Vị trí | Vai trò |
| --- | --- | --- |
| Bộ nhớ dự án | `CLAUDE.md` | Quy tắc dữ liệu, cổng độ chính xác, lệnh, agent nào làm gì |
| Subagent | `.claude/agents/` | `model-curator`, `hardware-curator`, `runtime-curator` (sonnet) thu thập; `data-verifier` (opus, model khác) kiểm chứng nguồn web; hồ sơ model được kiểm bằng script `tools/verify_hf.py`; `engine-engineer` sửa công thức; `accuracy-auditor` đo; `view-builder` làm giao diện |
| Skill / lệnh | `.claude/skills/` | `/refresh-models`, `/refresh-hardware`, `/refresh-runtimes`, `/verify-data`, `/add-architecture`, `/data-health`, `/build-view` |
| Hook | `.claude/hooks/` + `.claude/settings.json` | Chặn sửa giá trị `verified`; validate ngay sau mỗi lần ghi; không cho dừng khi cổng trượt; nạp tóm tắt độ tươi đầu phiên |
| Quyền | `.claude/settings.json` | Cho phép tool và domain nguồn chính thức; cấm TechPowerUp, proxy, force push |
| MCP | `.mcp.json` | Hugging Face MCP server (cần `HF_TOKEN`) |
| Chính sách dữ liệu | `data/policy/freshness.yaml`, `docs/data-policy.md` | Nhịp cập nhật, SLO, điều kiện auto-merge, ngưỡng cổng |
| Công cụ | `tools/` | `validate_data`, `accuracy`, `freshness_report`, `diff_guard`, `hf_fetch`, `promote`, `refmodel` |
| Engine | `engine/` | Công thức TypeScript + test; Python `tools/refmodel.py` là bản đối chiếu |
| Workflow | `.github/workflows/` | CI + cập nhật theo lịch bằng `anthropics/claude-code-action@v1` |

## Luồng cập nhật dữ liệu

```
 cron (ngày/tuần)
      │
      ▼
 /refresh-models ──► model-curator ──► tools/verify_hf.py (mã độc lập, tự trích lại)
                         │                    │ agree → tools/promote.py (chỉ model)
                         ▼                    ▼
                  validate_data ─► accuracy (TS vs Python, golden) ─► diff_guard
                                                                         │
                               ┌─────────────────────────────────────────┴───────────┐
                               ▼                                                     ▼
                  auto-merge-ok (chỉ thêm mới / provisional,               needs-human-review
                  có verifier đồng ý, golden không xấu đi)                 (đụng verified, giá trị
                               │                                           suy ra, đổi > 5%, >40 file,
                               ▼                                           code/policy, golden mới)
                     gh pr merge --auto
```

Lý do chi tiết: [docs/data-policy.md](docs/data-policy.md).

## Chạy local

Yêu cầu: Python ≥ 3.11, Node ≥ 22.18 (chạy thẳng file `.ts`), Claude Code.

```bash
uv sync                                    # tạo .venv từ uv.lock
npm test                                   # engine
uv run python3 -m unittest discover tools/tests   # parser Hugging Face (offline)
uv run python3 tools/validate_data.py
uv run python3 tools/accuracy.py
uv run python3 tools/freshness_report.py
export HF_TOKEN=hf_...                     # cho repo gated và MCP
claude                                     # hook và agent tự nạp từ .claude/
```

Trong Claude Code: `/data-health`, `/refresh-models Qwen/Qwen3-32B`, `/add-architecture deepseek_v3`, `/build-view 1`.

Người duyệt muốn sửa giá trị `verified` trong phiên của mình: `FITLENS_ALLOW_VERIFIED_EDIT=1 claude`.

## Thiết lập trên GitHub

1. Cài [Claude GitHub App](https://github.com/apps/claude) cho repo (hoặc chạy `/install-github-app` trong Claude Code).
2. Secrets:
   - `CLAUDE_CODE_OAUTH_TOKEN` — tạo bằng `claude setup-token` (dùng gói Pro/Max). Muốn trả theo token thì dùng `ANTHROPIC_API_KEY` và đổi input trong workflow thành `anthropic_api_key`.
   - `HF_TOKEN` — đọc repo gated trên Hugging Face
   - `DATA_BOT_TOKEN` — fine-grained PAT hoặc token GitHub App có quyền Contents + Pull requests. Cần token này vì PR tạo bằng `GITHUB_TOKEN` mặc định sẽ không kích hoạt CI.
3. Tạo nhãn: `data-auto`, `auto-merge-ok`, `needs-human-review`, `data-slo`.
4. Branch protection cho `main`: bắt buộc check `checks`; bật "Allow auto-merge"; bật "Require a pull request before merging" + "Require review from Code Owners" (xem `.github/CODEOWNERS`). Lý do: CI chạy `diff_guard.py` và `ci.yml` lấy từ chính PR, nên PR sửa code/cổng/policy chỉ được chặn bằng review của người.
   - `DATA_BOT_TOKEN` phải thuộc một GitHub App hoặc tài khoản bot riêng **không có quyền admin**, không phải PAT của owner. Nếu dùng PAT của admin, bot có thể merge hoặc push vượt branch protection. Repo một người: owner (admin) tự merge PR code của mình bằng quyền bypass.
5. Chạy tay `Refresh models (daily)` một lần bằng workflow_dispatch để kiểm tra.

Lịch mặc định (UTC): model 02:17 hằng ngày; phần cứng thứ Hai 03:23; runtime thứ Tư 03:41; báo cáo SLO thứ Sáu 01:07.

## Trạng thái hiện tại và việc tiếp theo

Đã chạy và xanh: validator (14 file), 4 golden case `formula` khớp giữa TypeScript và Python, 7 test engine, 6 test parser, các hook (giả lập sự kiện), diff guard (giả lập PR).

Chưa làm hoặc chưa kiểm được ở đây:

- `tools/hf_fetch.py` chưa chạy với Hugging Face thật (môi trường dựng harness không có mạng). Tham số `sort`/`filter` của API liệt kê model cần đối chiếu với https://huggingface.co/.well-known/openapi.md ở lần chạy đầu.
- `excerpt` trong dữ liệu mẫu được ghi từ bản tóm tắt trang nguồn; lần chạy `/verify-data` đầu tiên phải trích lại nguyên văn.
- Chưa có ca đo bộ nhớ thật nào (cổng 1 của lộ trình cần 30). Nguồn tốt nhất: log `llama_kv_cache: size = …` của llama.cpp và log khởi động của vLLM.
- Hệ số hiệu suất tốc độ cần ≥ 3 benchmark cùng phần cứng + runtime; ca tốc độ M2 Ultra đang `candidate` vì thiếu hồ sơ Llama-2-7B.
- Chưa có thư mục `ui/`, dữ liệu giá (`data/prices`), và `npm run typecheck` cần `npm i -D typescript @types/node`.
