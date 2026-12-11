# Đề xuất: `params_active` của model MoE tính cả tháp ảnh/âm thanh và đầu MTP

Ngày: 2026-12-11 · Cần người duyệt (needs-human-review) · Chưa sửa giá trị `verified` nào.

## Quan sát

`params_active` là số tham số đọc ở mỗi token khi decode. Engine dùng nó làm byte trọng số trong ước lượng tốc độ (`engine/src/memory.ts` `activeParams`, `tools/refmodel.py` `active_params`, `ui/src/roofline.ts`). Trước đây cả hai tool tính nó từ `params_total`:

`params_active = params_total − routed × (1 − k/E) − bảng đọc lazy`

Vì vậy giá trị này gồm cả:

- tháp ảnh/âm thanh (`visual.*`, `vision_tower.*`, `sound_encoder.*`…), mà llama.cpp đưa vào mmproj và không đọc ở mỗi token text;
- đầu MTP / NextN (`mtp.*`, hoặc `layers.N` với N ≥ `num_hidden_layers`), mà decode thường không chạy. Expert của đầu MTP cũng bị tính vào `routed`.

Ví dụ Qwen3.5-35B-A3B đang là 3,97 tỷ, Nemotron Omni 30B-A3B là 5,02 tỷ. Theo tên model ("A3B"), phần active chỉ khoảng 3–3,6 tỷ.

## Sửa tool (trong PR này, có test)

`params_active = params_language − routed_language × (1 − k/E)`. `params_language` vốn đã loại tháp ảnh/âm thanh, MTP và bảng đọc lazy; `routed_language` chỉ đếm expert thuộc phần ngôn ngữ. Áp dụng cho cả `hf_fetch.py` và `verify_hf.py`, mỗi tool tự cài.

Đã profile lại cả 42 hồ sơ MoE có tháp ảnh/âm thanh hoặc MTP ở cùng revision đang ghim. Ngoài `params_active`, không trường nào khác thay đổi. Kết quả kiểm độc lập: xem mục "Kiểm chứng".

## Giá trị đề xuất: 33 hồ sơ có `params_active` `verified`

| Hồ sơ | Hiện tại (verified) | Đề xuất | Chênh |
| --- | --- | --- | --- |
| `baidu/Unlimited-OCR` | 1 140 977 920 | **837 800 192** | -26.6% |
| `deepseek-ai/DeepSeek-V4-Flash-0731` | 14 773 442 494 | **13 801 959 511** | -6.6% |
| `deepseek-ai/DeepSeek-V4-Flash-DSpark` | 14 773 442 494 | **13 801 959 511** | -6.6% |
| `deepseek-ai/DeepSeek-V4-Flash-Vision-Exp` | 15 239 848 126 | **13 801 975 383** | -9.4% |
| `deepseek-ai/DeepSeek-V4-Flash` | 14 120 552 402 | **13 801 959 511** | -2.3% |
| `deepseek-ai/DeepSeek-V4-Pro-0813` | 52 367 449 610 | **49 781 408 099** | -4.9% |
| `deepseek-ai/DeepSeek-V4-Pro-DSpark` | 52 367 449 610 | **49 781 408 099** | -4.9% |
| `deepseek-ai/DeepSeek-V4-Pro` | 50 650 765 214 | **49 781 408 099** | -1.7% |
| `google/gemma-4-26B-A4B-it-qat-q4_0-unquantized` | 4 395 325 006 | **3 822 530 590** | -13.0% |
| `google/gemma-4-26B-A4B-it` | 4 395 325 006 | **3 822 530 590** | -13.0% |
| `nvidia/DeepSeek-V4.1-Flash-1017-NVFP4` | 18 125 925 074 | **16 792 502 384** | -7.4% |
| `nvidia/Gemma-4-26B-A4B-NVFP4` | 4 395 325 006 | **3 822 530 590** | -13.0% |
| `nvidia/GLM-5.3-Flash-NVFP4` | 18 326 510 430 | **17 376 721 726** | -5.2% |
| `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16` | 13 015 100 928 | **12 770 237 440** | -1.9% |
| `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-Base-BF16` | 13 857 463 814 | **13 015 100 928** | -6.1% |
| `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16` | 13 857 463 816 | **13 015 100 928** | -6.1% |
| `nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-NVFP4` | 13 857 463 818 | **13 015 100 930** | -6.1% |
| `nvidia/Qwen3.6-35B-A3B-NVFP4` | 3 966 060 400 | **3 454 988 928** | -12.9% |
| `Qwen/Qwen3.5-122B-A10B-FP8` | 10 406 346 992 | **9 771 788 544** | -6.1% |
| `Qwen/Qwen3.5-122B-A10B-GPTQ-Int4` | 10 405 837 040 | **9 771 288 576** | -6.1% |
| `Qwen/Qwen3.5-122B-A10B` | 10 405 837 040 | **9 771 288 576** | -6.1% |
| `Qwen/Qwen3.5-35B-A3B` | 3 966 060 400 | **3 454 988 928** | -12.9% |
| `Qwen/Qwen3.5-397B-A17B-GPTQ-Int4` | 18 083 997 680 | **17 349 040 896** | -4.1% |
| `Qwen/Qwen3.5-397B-A17B` | 18 083 997 680 | **17 349 040 896** | -4.1% |
| `Qwen/Qwen3.6-35B-A3B-FP8` | 3 966 210 992 | **3 455 136 128** | -12.9% |
| `Qwen/Qwen3.6-35B-A3B` | 3 966 060 400 | **3 454 988 928** | -12.9% |
| `Qwen/Qwen3.8-2.4T-A95B-FP8` | 96 402 263 936 | **95 290 692 992** | -1.2% |
| `Qwen/Qwen3.8-2.4T-A95B` | 96 399 406 976 | **95 287 866 752** | -1.2% |
| `Qwen/Qwen3.8-Flash-Next-FP8` | 7 895 793 100 | **7 307 138 596** | -7.5% |
| `Qwen/Qwen3.8-Flash-Next` | 7 895 646 099 | **7 306 994 595** | -7.5% |
| `Qwen/Qwen4-35B-A3B-FP8` | 4 357 103 764 | **3 832 046 756** | -12.1% |
| `Qwen/Qwen4-35B-A3B` | 4 357 040 787 | **3 831 985 315** | -12.1% |
| `zai-org/GLM-5.3-Flash` | 18 327 206 238 | **17 377 397 566** | -5.2% |

## Hồ sơ `provisional` (7): ghi lại trong PR này, không cần duyệt

| Hồ sơ | Hiện tại | Mới | Chênh |
| --- | --- | --- | --- |
| `deepseek-ai/DeepSeek-V4.1-Flash-1017` | 18 125 925 074 | 16 792 502 384 | -7.4% |
| `deepseek-ai/DeepSeek-V4.1-Flash` | 18 125 925 074 | 16 792 502 384 | -7.4% |
| `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16` | 5 017 768 302 | 3 580 076 352 | -28.7% |
| `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-FP8` | 5 017 735 000 | 3 580 076 352 | -28.7% |
| `nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4` | 5 017 735 000 | 3 580 076 352 | -28.7% |
| `nvidia/NVIDIA-NemotronLabs-AI-for-Media-Sports-Basketball` | 5 016 751 960 | 3 580 076 352 | -28.6% |
| `nvidia/NVIDIA-NemotronLabs-AI-for-Media-Sports-Tennis` | 5 017 735 000 | 3 580 076 352 | -28.7% |

`google/diffusiongemma-26B-A4B-it` và `nvidia/MiMo-V2.6-Flash-RL-NVFP4` ở `candidate`, không ghi trong đợt này.

## Tác động

- Tốc độ decode ước lượng của các model này tăng 1–40% (trọng số đọc mỗi token giảm 1,2–28,7%). Mức tăng lớn nhất ở model nhỏ có tháp lớn: Unlimited-OCR, Nemotron Omni, Gemma 4 26B-A4B, Qwen3.5/3.6-35B.
- View "có vừa không" không đổi, vì nó dùng `params_language`, không dùng `params_active`.

## Ngoài phạm vi (ghi lại để làm sau)

Model dense đa phương thức không có `params_active`. Engine (`activeParams`) khi đó dùng `params_total`, nên vẫn tính cả tháp ảnh vào byte đọc mỗi token. Muốn sửa phải đổi công thức engine: viết golden `formula` trước, rồi sửa cả `engine/src/memory.ts` và `tools/refmodel.py`.

## Cách áp dụng (sau khi duyệt)

Như `2026-12-10-glm53-nextn-mtp.md`: xoá `params_active` khỏi từng hồ sơ, chạy `hf_fetch.py profile <repo> --write` ở cùng revision, rồi `verify_hf.py` và `promote.py`.

## Kiểm chứng

Cả hai tool profile lại 41 hồ sơ (bỏ MiMo vì vẫn ở `candidate`) ở cùng revision. `verify_hf` ra `agree` cho cả 41, và `params_active` mới khớp giữa hai tool ở mọi hồ sơ được so.

## Đã áp dụng (2026-12-11)

Người duyệt (nghia203) cho phép sửa 33 giá trị `verified`. Đã áp dụng **28** giá trị. Với mỗi hồ sơ: xoá `params_active` cũ, chạy `hf_fetch.py profile --write` ở cùng revision, `verify_hf.py` ra agree, rồi `promote.py --by data-verifier`.

- 28 hồ sơ `verified`: `params_active` mới, đã promote lại.
- 5 hồ sơ Nemotron Omni/Sports: `params_active` mới. Lần trước giữ chúng ở `provisional` vì chính lỗi này, nay đã promote lên `verified`.
- 2 hồ sơ DeepSeek-V4.1-Flash gốc: `params_active` mới, vẫn ở `provisional` như trước.

**Còn lại (5, đã được cho phép nhưng chưa áp dụng):** `Qwen/Qwen3.8-2.4T-A95B`, `Qwen/Qwen3.8-2.4T-A95B-FP8`, `Qwen/Qwen3.8-Flash-Next`, `Qwen/Qwen3.8-Flash-Next-FP8`, `zai-org/GLM-5.3-Flash`. Mỗi repo có rất nhiều shard, nên `verify_hf` thất bại hoặc chạy quá lâu trên mạng di động. Các hồ sơ này giữ nguyên giá trị `verified` cũ (bảng trên) và sẽ được áp dụng trong một đợt sau, cũng bằng các bước trên.
