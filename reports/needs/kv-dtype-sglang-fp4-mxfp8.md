# Kiểu KV mới cần engine-engineer: SGLang v1.0.0

SGLang v1.0.0 cho `--kv-cache-dtype`: auto, fp8_e5m2, fp8_e4m3, mxfp8, bf16, bfloat16, nvfp4, fp4_mx_block16. Engine chưa có byte/phần tử cho `mxfp8`, `nvfp4`, `fp4_mx_block16` (nvfp4 và fp4_mx_block16 là thử nghiệm, có scale theo khối 16 giá trị cần tính vào kích thước).

Nguồn: https://github.com/sgl-project/sglang/blob/v1.0.0/docs/docs/advanced_features/server_arguments.mdx và quantized_kv_cache.mdx (lấy 2026-12-17).
