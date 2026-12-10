# nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16: hết blocker, còn việc phụ

Trạng thái hồ sơ: `provisional` (trước đó `candidate`). Ghim revision `45cdd367821cb229f1484dfa665954f738f710dc` (profile lại ngày 2026-12-08 vẫn ra revision này). `tools/verify_hf.py`: `agree`.

## Đã xử lý

- Engine đã hỗ trợ `gemma4_text` (golden `formula-gemma4-e4b-kv-shared-f16-32k`): layer full dùng `global_head_dim = 512`, 18 layer cuối (`num_kv_shared_layers`) không có KV cache riêng.
- `hf_fetch.py` đã đọc `global_head_dim`, `attention_k_eq_v`, `num_kv_shared_layers`.
- `params_language` không còn tính tower audio và các phép chiếu `embed_audio` / `embed_vision` (llama.cpp `TextModel.filter_tensors` bỏ chúng khỏi GGUF ngôn ngữ): 7828792362 → 7518069034.

## Còn lại (không chặn)

- Chưa có `params_per_layer` / `params_embedding` / `params_output`. `placement_params` chưa biết xếp `embed_tokens_per_layer` (Per-Layer Embeddings, 2818572288 tham số), `per_layer_model_projection` và `per_layer_projection_norm` vào thiết bị nào, nên view chia GPU/CPU chưa dùng được cho model này. Cần đọc llama.cpp để biết các tensor này đặt ở đâu trước khi thêm.
- Repo anh em `nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-4GB` chỉ có GGUF (Q4_K_M + mmproj), không có `config.json`, nên bỏ qua.

## Đã xử lý (2026-12-10): trọng số theo thiết bị

Theo llama.cpp c09e86b `src/models/gemma4.cpp` L57-68 và `src/llama-arch.cpp` L1233-1235:
- `embed_tokens_per_layer` (`per_layer_token_embd`) là tensor input: luôn ở CPU (đọc lười từ đĩa khi > 4 GiB) và không bao giờ được nạp lại làm output, kể cả khi model tied. Bảng này có trường riêng `params_embedding_per_layer`, để khi tied engine chỉ nhân bản `params_embedding` (token_embd).
- `per_layer_model_projection` và `per_layer_projection_norm` được tạo với số layer 0, nên tính vào `params_per_layer[0]`.
Golden `formula-split-weights-ple-tied-{cpu,gpu1}`: TS và Python khớp. Hồ sơ này, `gemma-4-E2B-it` và `gemma-4-E4B-it` được profile lại ở cùng revision, `verify_hf` trả `agree` và đã promote. View chia GPU/CPU giờ dùng được cho cả 3 model.
