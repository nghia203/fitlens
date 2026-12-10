# Harness phát triển FitLens với Claude Code

Tài liệu cho người phát triển. Giới thiệu website: [README](../README.md).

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
| Công cụ | `tools/` | `validate_data`, `accuracy`, `freshness_report`, `diff_guard`, `hf_fetch`, `verify_hf`, `promote`, `refmodel`, `build_ui_data`, `import_llama_bench` |
| Engine | `engine/` | Công thức TypeScript + test; Python `tools/refmodel.py` là bản đối chiếu |
| Giao diện | `ui/` | 8 trang view dùng chung thanh nav `ui/src/site.ts`; build bằng `npm run ui:build`, deploy GitHub Pages khi merge vào `main` |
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

Lý do chi tiết: [data-policy.md](data-policy.md).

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

Lịch mặc định (UTC): model ngày 1 và 15 lúc 02:17; phần cứng ngày 2 và 16 lúc 03:23; runtime ngày 3 và 17 lúc 03:41; báo cáo SLO thứ Sáu 01:07; deploy Pages hằng ngày 00:41 (cập nhật thứ tự trending).

## Trạng thái hiện tại và việc tiếp theo

Cập nhật 2026-12-09. Số liệu lấy từ `freshness_report.py`, `accuracy.py` và các lệnh test.

Đã chạy và xanh:

- `validate_data`: 482 file, 0 lỗi. 65 test Python và 95 test TypeScript (engine + UI) qua. Cổng độ chính xác qua.
- Dữ liệu model: 38 `verified`, 6 `provisional`, 15 `candidate`. Model chạy qua `hf_fetch.py` + `verify_hf.py` + `promote.py` (không cần LLM cho hồ sơ model).
- Golden case: 64 ca đo bộ nhớ thật `verified` (log `llama_kv_cache` của llama.cpp; vượt cổng 1 của lộ trình, cần 30), 96 ca tốc độ `verified` (Apple Silicon, NVIDIA CUDA, AMD ROCm), 8 ca `formula` `verified`. Sai số trung vị: bộ nhớ 0,0%, tốc độ khoảng 4%.
- Kiến trúc engine hỗ trợ (`engine/supported.json`): qwen3, qwen3_next, qwen3_5 (dense + MoE), deepseek_v3, deepseek_v32, deepseek_v4, deepseek_v41_text, gpt_oss, gemma4_text, olmo3, olmicro, aion_instruct. DeepSeek-V4 (attention `compressed`) và cache sliding window có đệm `n_ubatch` của llama.cpp đã có.
- Giao diện: 8 view, build được và deploy lên GitHub Pages.

Chưa làm hoặc còn hạn chế:

- Model bị chặn vì engine chưa hỗ trợ (xem `reports/needs/`, 17 file): `nemotron_h` (Nemotron 3 Super/Ultra/Nano/Lightning), `gemma4_unified_text` (Gemma 4 12B), `qwen4_*`, `granite`, `mistral_large4`, kiến trúc byte-level của allenai (Bolmo, Bwen, Blama). Các bản "assistant" của Gemma 4 là drafter dùng chung KV với model chính, cần quyết định thiết kế trước.
- Chưa có số đo thật cho DeepSeek-V4; 3 golden `formula` V4 ở `provisional`. DeepSeek-V4.1 Flash (2 hồ sơ) đã lên `provisional`, bảng engram đọc lazy từ đĩa nên không tính vào VRAM; cũng chưa có số đo thật.
- Ca tốc độ AMD RX 7800 XT và RX 9070 vẫn `candidate`: hai build llama.cpp cách nhau 152, vượt `pool_builds_within` 150. Ca NVIDIA RTX 2060 SUPER lệch khoảng 42%, còn trong ngưỡng nhưng gần sát.
- Chưa mô hình hoá: `-ub` do người dùng chọn (UI mặc định 512), `--swa-full`, `--no-kv-unified` nhiều chuỗi, speculative decoding, lớp MTP trong GGUF, vLLM cho attention `compressed`.
- `data/prices` mới có hai bản ghi Azure H100.
- `engine/supported.json` chỉ nhận kiến trúc có golden case; thêm kiến trúc mới theo `/add-architecture`.
