# Đề xuất: cache cửa sổ trượt (SWA) có đệm của llama.cpp và ca verified `formula-gpt-oss-20b-swa-f16-32k`

Ngày: 2026-12-09 · Nhánh: `engine/swa-padding` · Cần người duyệt quyết định (mục 4).

## 1. Vấn đề

llama.cpp không cấp `min(context, sliding_window)` ô cho layer sliding. `llama_kv_cache_iswa` (src/llama-kv-cache-iswa.cpp L73 @d264076) cấp:

```
size_swa = GGML_PAD(min(kv_size, n_swa * (unified ? n_seq_max : 1) + n_ubatch), 256)
```

Log thật (issue của ggml-org/llama.cpp) xác nhận:

| Issue | Model | ctx, chuỗi, n_ubatch | Ô SWA lý tưởng | Ô SWA thật |
| --- | --- | --- | --- | --- |
| #19981 (b8180) | gpt-oss-20b | 4096, 1, 512 | 128 | 768 (18.00 MiB) |
| #18996 (b7789), #18786 (b7713) | gpt-oss-20b | 4096 x 4 unified, 512 | 4 x 128 = 512 | 1024 (24.00 MiB) |
| #15517 (b6250) | gpt-oss-120b | 131072, 1, 2048 | 128 | 2304 (81.00 MiB) |
| #21690 (b8864) | Gemma-4-31B-it, q4_0 | 131072, 1, 1024 | 1024 | 2048 (450.00 MiB) |

Bốn ca `formula` mới (provisional, kỳ vọng = đúng số MiB trong log) khoá công thức này: `formula-gpt-oss-20b-swa-llamacpp-ub512-f16-4k`, `...-4k-x4-unified`, `formula-gpt-oss-120b-swa-llamacpp-ub2048-f16-128k`, `formula-gemma4-31b-swa-llamacpp-ub1024-q4-0-128k`.

## 2. Đã làm (không đụng ca verified)

- Engine (`layerMemory`, `kvCacheBytes`, `deviceMemory`, `FitInput.nUbatch`) và `tools/refmodel.py` nhận `n_ubatch` tuỳ chọn.
  - Không có `n_ubatch`: giữ công thức lý tưởng `min(context, window)` mỗi chuỗi (mọi ca verified giữ nguyên).
  - Có `n_ubatch`: layer sliding = `GGML_PAD(min(C x S, W x S + n_ubatch), 256)` ô cho cả S chuỗi (unified).
  - DeepSeek-V4 (`compressed`) dùng cùng tham số thay hằng số 512 cũ và bắt buộc phải có nó; hai ca provisional của nó thêm `"n_ubatch": 512` vào input, kỳ vọng không đổi.
- Các nơi mô phỏng llama.cpp truyền 512 (mặc định của llama.cpp, ghi `shortcut:`): UI `fitInput` (view 1, 2, 3, 5 qua `fitMemory`), `layersInput` (view 4), `gridInput` (view 5), `buildRoofline` (view 7); `tools/accuracy.py`: ca đo thật `memory`/`speed` có runtime `llama-cpp` và fit tốc độ decode (llama-bench).
- Không có ca đo thật (`memory`/`speed`) nào có layer sliding, nên không số đo nào đổi: sai số trung vị bộ nhớ 0,00% trước và sau, tốc độ 4,09% trước và sau.

## 3. Ca `formula-gpt-oss-20b-swa-f16-32k` (verified)

Ca này mã hoá công thức lý tưởng (`12 x 2048 x 128` cho phần sliding, tổng 808452096 byte). llama.cpp thật giữ 768 ô ở n_ubatch 512 (không phải 128), tức 824180736 byte ở 32768 token (+1,95%).

**Đề xuất: giữ nguyên ca này** và coi nó là ca của "runtime lý tưởng" (không có `n_ubatch`, ví dụ vLLM chỉ giữ cửa sổ). Engine vẫn tính đúng nó khi input không có `n_ubatch`. Không sửa `expected`. Nếu người duyệt đồng ý, chỉ cần thêm một câu vào `note` qua quy trình promote/verify (ví dụ: "công thức lý tưởng, không có n_ubatch; llama.cpp xem formula-gpt-oss-20b-swa-llamacpp-ub512-f16-4k"). Agent không tự sửa ca verified.

## 4. Các ca sẽ đổi nếu mặc định khác (vd. nếu engine coi thiếu `n_ubatch` = 512)

Kỳ vọng hiện tại so với giá trị khi thêm `n_ubatch: 512`:

| Trạng thái | Ca | Hiện tại | Với n_ubatch 512 | Chênh |
| --- | --- | --- | --- | --- |
| verified | formula-gpt-oss-20b-swa-f16-32k | 808452096 | 824180736 | +1,95% |
| verified | formula-synthetic-hybrid-swa | 41943040 | 46137344 | +10,00% |
| provisional | formula-aion-instruct-swa-f16-32k | 1115684864 | 1159725056 | +3,95% |
| provisional | formula-gemma4-26b-a4b-kv-global-heads-f16-32k | 880803840 | 985661440 | +11,90% |
| provisional | formula-gemma4-e4b-kv-shared-f16-32k | 557842432 | 578813952 | +3,76% |
| provisional | formula-olmo3-swa-f16-32k | 2952790016 | 3053453312 | +3,41% |
| candidate | formula-layer-kv-sliding-indexer | 786432 | 1179648 | +50,00% |

Ca vLLM (`formula-vllm-*`) không dùng `n_ubatch` nên không đổi. Không ca đo thật `memory`/`speed` nào đổi.

Câu hỏi cho người duyệt:
1. Đồng ý giữ hai ca verified như ca "lý tưởng" (mục 3), hay muốn thêm ca llama.cpp song song cho `formula-synthetic-hybrid-swa`?
2. Các ca provisional ở trên (Gemma 4, OLMo 3, Aion) mô tả model chạy chủ yếu trên llama.cpp: có muốn đổi chúng sang có `n_ubatch: 512` (provisional nên được phép) không? Agent chưa đổi để giữ phạm vi nhỏ.
3. UI hiện view 4 (thẻ "Bộ nhớ nằm ở đâu") theo số llama.cpp; test UI của Gemma 4 E4B giờ là kỳ vọng golden + 20 x 2048 x 512 byte đệm.

## 5. Chưa mô hình hoá

- KV không unified (`--no-kv-unified`, hay `--parallel` cố định với một số bản): mỗi chuỗi một stream `GGML_PAD(min(C, W + n_ubatch), 256)`, lớn hơn unified khi S > 1 (S x (W + n_ubatch) so với W x S + n_ubatch). Bằng chứng: llama-kv-cache-iswa.cpp L73 (`unified ? n_seq_max : 1`), llama-context.cpp L397-401 (n_ctx_seq = n_ctx / n_seq_max khi không unified). Các log đa chuỗi có trong tay (#18996, #18786) đều unified (mặc định llama-server khi n_parallel auto).
- `--swa-full` (SWA = toàn bộ context), `-ub` khác 512 trong UI, việc llama.cpp làm tròn n_ctx_seq lên bội 256 khi không unified.
- Tốc độ (view 7): coi số byte KV đọc mỗi token = số ô đã cấp; chưa có số đo tốc độ nào cho model có SWA để kiểm.

## Đã áp dụng (2026-12-14)

Người duyệt: 1 đồng ý, 2 đổi, 3 có.

1. `formula-gpt-oss-20b-swa-f16-32k` (verified): giữ `expected`, chỉ thêm một câu vào `note` (công thức lý tưởng, llama.cpp xem ca ub512). `formula-synthetic-hybrid-swa` giữ nguyên.
2. Thêm `n_ubatch: 512` và đổi `expected` cho 3 ca provisional: OLMo 3 (3053453312), Gemma 4 26B A4B (985661440), Gemma 4 E4B (578813952). `note` ghi cả số lý tưởng. **Bỏ qua Aion**: ca đó ghi llama.cpp chưa hỗ trợ `aion_instruct` (công thức theo transformers), nên đệm của llama.cpp không áp dụng.
3. Thêm `formula-synthetic-hybrid-swa-llamacpp-ub512` (provisional, 46137344).

## `--swa-full` (2026-12-14)

Engine, `refmodel.py` và `cli.ts` nhận `swa_full` tuỳ chọn (cần `n_ubatch`): layer sliding giữ cả context như layer full (`size_swa = size_base`, llama-kv-cache-iswa.cpp L76-80). Ca khoá: `formula-gpt-oss-20b-swa-full-llamacpp-ub512-f16-4k` (provisional, 201326592 byte, theo mã nguồn, không có log đo thật). Chưa có công tắc trong UI; DeepSeek-V4 không áp dụng.

## `--no-kv-unified` (2026-12-14)

Engine, `refmodel.py` và `cli.ts` nhận `kv_unified` tuỳ chọn (mặc định true; false cần `n_ubatch`). Khi false, mỗi chuỗi một stream `n_ctx_seq = pad256(C)` ô (llama-context.cpp L443-444); layer sliding giữ `pad256(min(n_ctx_seq, W + n_ubatch))` ô mỗi stream (llama-kv-cache-iswa.cpp L73, tensor `[n_embd, kv_size, n_stream]` ở llama-kv-cache.cpp). Layer full cũng làm tròn context mỗi chuỗi lên bội 256. Kết hợp được với `swa_full`. Ca khoá: `formula-gpt-oss-20b-swa-llamacpp-ub512-f16-4k-x4-no-kv-unified` (provisional, 478150656 byte so với 427819008 khi unified; theo mã nguồn, không có log đo thật). Chưa có công tắc UI; DeepSeek-V4 không áp dụng.
