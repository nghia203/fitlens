# FitLens

**Model LLM nào chạy vừa GPU của bạn?** Chọn model và phần cứng, FitLens cho thấy bộ nhớ chia thế nào giữa trọng số, KV cache và trạng thái hồi quy. Bạn đổi context, quant, số chuỗi hay số GPU và thấy ngay con số dịch chuyển. Mỗi con số có nguồn và có dải sai số.

🌐 **https://hostyourllms.tech/**

Mở trang lần đầu, bạn thấy model đang trending trên Hugging Face, chạy trên phần cứng mạnh nhất có trong dữ liệu. Nút **Chia sẻ** tạo link mang đúng cấu hình đang xem.

## 9 góc nhìn

| Nhóm | View | Trả lời câu hỏi |
| --- | --- | --- |
| Bộ nhớ | **Kiểm tra cấu hình** | VRAM chia thế nào giữa trọng số, KV cache và trạng thái, và có vừa không? |
| | **Context tối đa** | Context dài nhất chạy được trước khi hết bộ nhớ, đọc theo cả dải sai số. |
| | **Theo từng layer** | Từng layer giữ bao nhiêu trọng số, KV cache hoặc trạng thái? |
| | **Nhiều GPU · offload** | Chia model qua nhiều GPU hoặc đẩy một phần layer sang RAM: mỗi thiết bị cần bao nhiêu? |
| Lựa chọn | **Máy tôi chạy được gì** | Chọn phần cứng, thấy mọi model chạy vừa: quant tốt nhất, context tối đa và tốc độ ước tính. |
| | **Chọn quant** | So mọi mức quant với mọi độ dài context trên cùng một phần cứng. |
| | **So sánh cấu hình** | Đặt tối đa 3 cấu hình cạnh nhau trên cùng một thang đo. |
| Hiệu năng | **Phục vụ · vLLM** | Bao nhiêu người dùng đồng thời với vLLM: trọng số, overhead, rồi phần còn lại thành pool KV (PagedAttention). |
| | **Tốc độ · roofline** | Tốc độ decode ước lượng theo context, và thời gian mỗi token tiêu vào đâu. |

Có sẵn file GGUF? Bấm nút file cạnh ô model (hoặc kéo thả file vào trang): FitLens đọc header ngay trong trình duyệt, không tải file lên, rồi tính trọng số đúng theo kiểu của từng tensor trong file. Model chia nhiều phần thì chọn cả các phần.

Đã chạy thử? Trang "Kiểm tra cấu hình" và "Phục vụ · vLLM" có lệnh chạy đúng cấu hình đang xem (llama.cpp, Ollama, vLLM). Dán log khởi động vào thẻ "So với máy thật" để đặt số đo thật (trọng số, KV cache, buffer tính toán, pool KV của vLLM) cạnh dự đoán; nếu log chạy model hay context khác, FitLens chỉ ra chỗ khác và chỉnh cấu hình theo log bằng một nút bấm.

Ô tìm kiếm (⌘K) hiểu câu hỏi tự nhiên, ví dụ "Gemma 4 31B trên RTX 4090, context 32K", "deepseek v4 flash h100 1m" hay "RTX 3090 chạy được gì".

**Vừa khít** ([hostyourllms.tech/game.html](https://hostyourllms.tech/game.html)) là game mỗi ngày trên chính các con số này: nạp model vào năm card cho đầy nhất có thể, tràn thì mất điểm card đó. Trong ngày, ai cũng chơi cùng một bộ bài.

## Cách tính

FitLens không đoán bằng hệ số chung. Bộ máy tính (`engine/`) cài lại cách llama.cpp và vLLM cấp phát bộ nhớ cho từng kiến trúc, với dẫn chứng từ mã nguồn của chúng:

- **Trọng số:** số tham số đếm từ header safetensors, nhân số bit trên mỗi trọng số đo được của từng mức quant (Q4_0 … F16). Khi chia layer, phần embedding nằm ở RAM và output nằm ở GPU cuối, đúng như llama.cpp.
- **KV cache:** theo từng loại attention:
  - MHA, GQA, MQA;
  - MLA (DeepSeek);
  - sliding window (có đệm `n_ubatch` như llama.cpp);
  - attention nén của DeepSeek-V4;
  - cache khoá của sparse indexer (DeepSeek-V3.2, Qwen4 QSA, GLM5-Next k-pool).
- **Trạng thái hồi quy:** Gated DeltaNet, KDA và Mamba2 có state cố định theo số chuỗi, không lớn dần theo context.
- **vLLM:** số block KV trong pool PagedAttention, nhóm KV cache cho model hybrid.
- **Tốc độ:** mô hình roofline theo băng thông bộ nhớ, hiệu chỉnh trên benchmark llama.cpp thật theo từng hãng, loại phần cứng và mức quant.

Mọi kết quả là một **dải** (thấp, điển hình, cao). Độ rộng dải lấy từ sai số đo được trên các ca thật, không đặt tay.

Hiện tại, tính đến 2026-12-10:
- **Bộ nhớ:** 64 ca so với log `llama_kv_cache` của llama.cpp, sai số trung vị 0%.
- **Tốc độ:** 96 ca benchmark (Apple Silicon, NVIDIA CUDA, AMD ROCm), sai số trung vị khoảng 4%.

Hai bản cài công thức độc lập, TypeScript (`engine/`) và Python (`tools/refmodel.py`), phải khớp nhau trong 0,1% mới được deploy.

## Dữ liệu

Tính đến 2026-12-10, trang hiển thị:
- **142 model**, đọc từ Hugging Face ở revision ghim cố định: Qwen 3/3.5/3.6/4, DeepSeek V3/V3.2/V4, Gemma 4, GLM-5.3, gpt-oss, Nemotron, OLMo…
- **50 phần cứng:** GPU NVIDIA và AMD, GPU datacenter, Apple Silicon.

Mỗi giá trị đi kèm nguồn, ngày lấy và trạng thái:
- **verified:** một bộ kiểm độc lập đã trích lại từ nguồn và ra cùng kết quả;
- **chưa xác minh:** có nguồn nhưng chưa qua bước kiểm độc lập; giao diện ghi rõ nhãn này.

Dữ liệu tự cập nhật: model mới được tìm, profile và kiểm chứng hai tuần một lần, phần cứng và runtime cũng vậy. Model có kiến trúc engine chưa hỗ trợ sẽ không hiện, thay vì hiện số sai. Danh sách những gì còn thiếu ở `reports/needs/`.

## Giới hạn hiện tại

- Chưa tính overhead và activation (compute buffer). Giao diện ghi chú điều này cạnh thanh bộ nhớ.
- Cache của sparse indexer khi chạy bằng vLLM chưa được mô hình hoá. View vLLM báo lỗi thay vì đưa số sai.
- Hiệu chỉnh tốc độ phần lớn dựa trên benchmark Llama-2-7B; với kiến trúc khác (MoE, hybrid), con số tốc độ kém chắc chắn hơn.
- Chưa mô hình hoá speculative decoding và lớp MTP khi chạy.

## Chạy local

Yêu cầu: Node ≥ 22.18 và [uv](https://docs.astral.sh/uv/).

```bash
uv sync
npm ci && npm ci --prefix web
npm run dev         # build dữ liệu + giao diện, mở server phát triển
npm test            # test engine và giao diện
uv run python3 tools/accuracy.py   # golden test, so TypeScript với Python
```

## Đóng góp

- Thấy số sai hoặc thiếu model, phần cứng: mở [issue](https://github.com/nghia203/fitlens/issues). Kèm nguồn nếu có: log llama.cpp, trang thông số của hãng.
- Quy tắc dữ liệu và độ chính xác: [CLAUDE.md](CLAUDE.md), [docs/data-policy.md](docs/data-policy.md).
- Cách repo được phát triển và cập nhật dữ liệu bằng Claude Code (agent, hook, workflow, thiết lập GitHub): [docs/harness.md](docs/harness.md).
