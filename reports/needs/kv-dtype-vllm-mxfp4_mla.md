# Kiểu KV mới cần engine-engineer: vLLM v0.35.0

`mxfp4_mla` có trong `CacheDType` của vLLM v0.35.0 và chưa có ở docs-stable@2026-12-04. Engine chưa có byte/phần tử cho kiểu này (cũng như các kiểu fp4/int4/turboquant/octave đã có trong hồ sơ).

Nguồn: https://github.com/vllm-project/vllm/blob/v0.35.0/vllm/config/cache.py (lấy 2026-12-17), mục `CacheDType`.
