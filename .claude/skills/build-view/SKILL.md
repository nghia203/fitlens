---
name: build-view
description: "Xây hoặc sửa một view trực quan hoá của FitLens theo đặc tả trong proposal (8 view, mỗi view một câu hỏi)."
argument-hint: "<số view 1-8>"
disable-model-invocation: true
allowed-tools: Agent Bash(npm *) Bash(node *) Read Write Edit Grep Glob
---

Đặc tả 8 view (từ proposal, mục "Thiết kế trực quan hoá"):

| # | View | Câu hỏi |
| --- | --- | --- |
| 1 | Thanh VRAM xếp chồng | Kiểm tra cấu hình |
| 2 | Đường cong theo context | Context tối đa là bao nhiêu? |
| 3 | Ma trận quant × context | Nên chọn quant nào? |
| 4 | Giải phẫu model theo layer | Bộ nhớ nằm ở đâu trong model? |
| 5 | Lưới GPU | Chia nhiều GPU hoặc offload thế nào? |
| 6 | Mô phỏng người dùng đồng thời | Phục vụ được bao nhiêu người? |
| 7 | Roofline | Nhanh tới đâu, nghẽn ở đâu? |
| 8 | So sánh cạnh nhau | Chọn cấu hình nào? |

Giao view số `$ARGUMENTS` cho subagent `view-builder`. Nếu view cần một phép tính engine chưa có (vd. view 6 cần mô phỏng block KV), giao phần đó cho `engine-engineer` trước, rồi mới làm giao diện.

Xong thì chạy `npm test` và chụp màn hình view với một cấu hình lấy từ `data/golden`.
