# Chính sách dữ liệu: cập nhật nhanh mà không đánh đổi độ chính xác

File cấu hình thật: [`data/policy/freshness.yaml`](../data/policy/freshness.yaml). Tài liệu này giải thích lý do.

## Ý tưởng chính

Hai mục tiêu kéo ngược nhau:

- **Bám sát**: model mới ra hàng ngày, GPU mới ra vài tháng một lần, runtime đổi mặc định mỗi bản phát hành.
- **Chính xác**: một con số sai về VRAM có thể khiến người dùng mua nhầm phần cứng.

FitLens không chọn một trong hai. Nó **tách dữ liệu thành các trạng thái** và cho mỗi trạng thái một mức kiểm soát khác nhau:

```
             tự động                    tự động / người duyệt              người duyệt
 candidate ───────────► provisional ─────────────────────────► verified ───────────► deprecated
 (ẩn)        verifier   (hiện, có nhãn     nguồn thứ hai,          (hiện, dùng làm       (giữ lịch sử)
             đồng ý     "chưa xác minh")   benchmark, hoặc          kỳ vọng golden)
                                           đọc thẳng từ file
```

- Dữ liệu mới đi rất nhanh tới `provisional`, nên người dùng thấy model/GPU mới gần như ngay.
- Nhãn "chưa xác minh" trên giao diện cho người dùng biết mức tin cậy.
- `verified` mới là chuẩn để đo độ chính xác. Không agent nào được tự đổi giá trị `verified`.

## Phạm vi dữ liệu

Cấu hình trong `discovery` của [`data/policy/freshness.yaml`](../data/policy/freshness.yaml).

- **Model**: chỉ nhận model **open weight** (file trọng số tải được công khai, kể cả repo gated chỉ cần đồng ý license) và **ra đời từ 2026-01-01 trở đi** (tính theo ngày tạo repo gốc trên Hugging Face; bản quant/fine-tune tính theo model gốc). Model cũ hơn đã có hồ sơ không xoá mà chuyển dần sang `deprecated`. Chỉ nhận **LLM decoder** (`pipeline_tag` trên Hugging Face thuộc `allowed_pipeline_tags`: `text-generation`, `image-text-to-text` cho LLM có vision như Qwen3.5, hoặc `any-to-any` cho LLM đa phương thức nhỏ như Gemma 4 E2B/E4B/12B; `discover` truy vấn từng tag); model embedding, reranker và các tác vụ khác bị `hf_fetch.py profile` từ chối, kể cả khi `config.json` ghi kiến trúc `...ForCausalLM`.
- **Model drafter**: repo "assistant" của Gemma 4 (4 layer, `num_kv_shared_layers` = số layer, dùng chung KV với model chính để speculative decoding) **không được liệt kê** như model riêng; `hf_fetch.py` từ chối model có `num_kv_shared_layers == num_hidden_layers`. Quyết định của nghia203, 2026-12-09. Nếu sau này cần hỗ trợ speculative decoding, thiết kế riêng: trọng số drafter cộng vào model chính, không cộng KV (cần đổi schema, engine, UI).
- **Phần cứng**: danh sách GPU cần có hồ sơ lấy từ các GPU đang cho thuê trên **vast.ai**. vast.ai chỉ dùng để chọn GPU nào; thông số (VRAM, băng thông, TFLOPS) vẫn lấy từ trang của hãng như mục dưới.

## Mỗi loại dữ liệu một nhịp

| Loại dữ liệu | Kiểm tra | Mục tiêu bám sát | Tự động merge khi | Bắt buộc người duyệt khi |
| --- | --- | --- | --- | --- |
| Model (config, header safetensors/GGUF) | Hằng ngày | Model phổ biến mới hiện trong 24 giờ | Đọc từ file ở commit cố định, kiến trúc đã hỗ trợ, verifier đồng ý, golden không xấu đi | Kiến trúc chưa hỗ trợ; thiếu trường; đụng giá trị verified |
| Phần cứng | Hằng tuần | GPU mới hiện trong 7 ngày kể từ khi hãng đăng thông số | Không bao giờ tự lên `verified`; tự lên `provisional` nếu có nguồn hãng + verifier đồng ý | Đổi giá trị verified; dùng giá trị suy ra; thiếu băng thông |
| Runtime (llama.cpp, vLLM, SGLang, Ollama, MLX) | Hằng tuần | Bản mới có hồ sơ trong 14 ngày | Thêm phiên bản mới, không đổi mặc định | Mặc định thay đổi; bỏ một kiểu KV |
| bpw của quant | Hằng tháng | — | Có | — |
| Benchmark | Liên tục (người dùng gửi) + import hằng tuần | — | Vào `candidate` | Chỉ ảnh hưởng hệ số hiệu suất khi có ≥ 3 mẫu, lệch ≤ 15%, có log |
| Giá thuê GPU | Hằng ngày | Hiện ngày lấy; xám đi sau 7 ngày | Có | — |

Vì sao model được tự động nhiều nhất: giá trị được **đọc** từ file, không phải **diễn giải** từ trang web. Sai số chỉ đến từ lỗi parser, và lỗi parser bị bắt bởi golden test.

Vì sao phần cứng chặt nhất: trang của hãng viết cho con người, hay thiếu số (RTX 5090 không ghi băng thông) hoặc ghi số có điều kiện (TFLOPS của H100 tính cả sparsity).

## Các lớp bảo vệ độ chính xác

1. **Mọi giá trị có nguồn.** Mỗi trường lưu `value`, `unit`, `sources[]` (URL, ngày lấy, trích đoạn ngắn), `method`, `status`. Thiếu nguồn → `tools/validate_data.py` từ chối.
2. **Hai lần trích xuất độc lập.** Curator trích giá trị; người kiểm trích lại từ cùng nguồn mà không xem kết quả của curator. Lệch là dừng. Với hồ sơ model, người kiểm là `tools/verify_hf.py`: mã riêng, không import `hf_fetch.py`, đọc lại config và header safetensors ở commit ghim, nên không cần LLM. Với trang web (phần cứng, runtime), người kiểm là `data-verifier` (model khác curator).
3. **Kiểm tra hợp lý.** Khoảng giá trị hợp lệ trong `plausibility` của policy, và các ràng buộc chéo (vd. `num_heads × head_dim` khớp kích thước tensor).
4. **Golden test.** Các cặp (cấu hình, số đo thật từ log). Cổng: sai số bộ nhớ trung vị ≤ 10%, không ca nào > 25%, tốc độ trung vị ≤ 25%. Không thay đổi nào được làm trung vị xấu đi quá 1 điểm phần trăm.
5. **Hai bản cài đặt công thức.** Engine TypeScript và bản tham chiếu Python (`tools/refmodel.py`) phải cho cùng kết quả (lệch ≤ 0,1%).
6. **Giới hạn khối lượng.** PR tự động đổi hơn 40 file, hoặc đổi giá trị provisional quá 5%, bị chuyển sang người duyệt. Đây thường là dấu hiệu scraper hỏng.
7. **Hook chặn ngay trong phiên Claude Code.** `guard_verified.py` từ chối mọi lần sửa giá trị `verified`, trừ khi người chạy phiên đặt `FITLENS_ALLOW_VERIFIED_EDIT=1`.

## Hết hạn dữ liệu

`tools/freshness_report.py` so ngày lấy của từng giá trị với policy:

- Phần cứng `verified` quá 180 ngày chưa kiểm lại → cảnh báo "cần xác minh lại".
- Giá quá 7 ngày → giao diện làm mờ.
- Model có commit mới trên Hub mà hồ sơ còn ghim commit cũ → mở việc cập nhật.

Báo cáo chạy hằng tuần; vượt SLO thì mở issue.
