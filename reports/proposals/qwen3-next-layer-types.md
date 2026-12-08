# Đề xuất: thêm `layer_types` cho 3 hồ sơ `qwen3_next` (Qwen3-Coder-Next)

> **Trạng thái (2026-12-08): đã xử lý** trên nhánh `engine/qwen3-next`: `hf_fetch.py` và `verify_hf.py` suy ra `layer_types` từ `full_attention_interval`, golden `formula-qwen3-next-kv-f16-262k` + `formula-qwen3-next-recurrent-state-1seq`, `qwen3_next` vào `engine/supported.json`, 3 hồ sơ có `layer_types` (verified qua `verify_hf` + `promote.py`), `attention = hybrid`, đã gỡ `warning`.

Ngày: 2026-12-08 · Cần người duyệt (needs-human-review) · Chưa sửa dữ liệu nào.

## Vấn đề

Ba hồ sơ đang `verified`:

| File | Revision |
| --- | --- |
| `data/models/qwen--qwen3-coder-next.json` | `a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb` |
| `data/models/qwen--qwen3-coder-next-base.json` | `1b6df59d5f75ab51edb9ad8cb3ea69c5d0aedd57` |
| `data/models/qwen--qwen3-coder-next-fp8.json` | `da6e2ed27304dd39abadd9c82ef50e8de67bdd4c` |

Cả ba có các trường Gated DeltaNet `linear_*` nhưng không có `layer_types`, và `architecture.attention = "gqa"`.
Khi không có `layer_types`, engine (`engine/src/memory.ts`, `layerKinds`) và `tools/refmodel.py` (`_layer_kinds`) coi cả 48 layer là full attention. Kết quả là KV cache bị tính gấp 4 lần, còn trạng thái hồi quy của các layer linear bị tính bằng 0.

**Hiện giờ view 1–5 đang hiện số sai cho ba model này**, vì chúng `verified` + `engine_supported: true`, nên `tools/build_ui_data.py` vẫn đưa chúng ra giao diện.

## Nguyên nhân

`config.json` ở cả ba revision đã ghim đều có `full_attention_interval: 4` và `num_hidden_layers: 48`, nhưng **không có** khoá `layer_types`:

- https://huggingface.co/Qwen/Qwen3-Coder-Next/blob/a7fbcb5c0e12d62a448eaa0e260346bf5dcc0feb/config.json
- https://huggingface.co/Qwen/Qwen3-Coder-Next-Base/blob/1b6df59d5f75ab51edb9ad8cb3ea69c5d0aedd57/config.json
- https://huggingface.co/Qwen/Qwen3-Coder-Next-FP8/blob/da6e2ed27304dd39abadd9c82ef50e8de67bdd4c/config.json

transformers tự suy ra `layer_types` từ `full_attention_interval`. Đoạn code dưới đây lấy từ
https://github.com/huggingface/transformers/blob/71365fe15f003d4a0b405d9b2587bc7b6934e279/src/transformers/models/qwen3_next/configuration_qwen3_next.py (dòng 123–131):

```python
    def __post_init__(self, **kwargs):
        kwargs.setdefault("partial_rotary_factor", 0.25)  # assign default for BC
        self.mlp_only_layers = [] if self.mlp_only_layers is None else self.mlp_only_layers
        if self.layer_types is None:
            interval_pattern = kwargs.pop("full_attention_interval", 4)
            self.layer_types = [
                "linear_attention" if bool((i + 1) % interval_pattern) else "full_attention"
                for i in range(self.num_hidden_layers)
            ]
```

`tools/hf_fetch.py` chỉ ghi `layer_types` khi config có sẵn khoá này (khối `if tc.get("layer_types")`). `detect_attention` cũng chỉ nhận ra kiến trúc lai qua `layer_types`. Vì vậy công cụ trả về `gqa`. Đây là lỗi của tool, giá trị trong config không sai.

## `layer_types` đúng (giống nhau cho cả ba model)

Với interval = 4 và 48 layer: layer có chỉ số (đếm từ 0) 3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47 là `full_attention` (12 layer). 36 layer còn lại là `linear_attention`. Mẫu này lặp lại 12 lần:

```
["linear_attention", "linear_attention", "linear_attention", "full_attention"] × 12
```

Kiểm chéo độc lập: `params_per_layer` (verified, đếm từ tensor) có layer 3, 7, 11, … nhỏ hơn (1642076672 so với 1648531648), khớp với vị trí các layer full attention.

## Ảnh hưởng đến KV (f16, 1 sequence; số do engine `node engine/src/cli.ts` tính, `tools/refmodel.py` cho kết quả trùng khớp)

Hình dạng lấy từ hồ sơ: `num_key_value_heads = 2`, `head_dim = 256` → 2 × 2 × 256 × 2 = 2048 byte/token/layer.

| Context | Hiện tại (48 layer full) | Đúng (12 layer full) | Chênh |
| --- | --- | --- | --- |
| 32 768 | 3 221 225 472 B (3,00 GiB) | 805 306 368 B (0,75 GiB) | ×4 |
| 262 144 (max) | 25 769 803 776 B (24,00 GiB) | 6 442 450 944 B (6,00 GiB) | ×4 |

Trạng thái hồi quy (`recurrent_state_bytes`, f32, 1 sequence) hiện là 0. Giá trị đúng là 79 036 416 B (≈ 75,4 MiB) cho 36 layer linear. Con số này không phụ thuộc context.

Kết quả ở ba model trùng nhau vì hình dạng giống nhau.

## Vì sao chưa sửa ngay

1. Không sửa giá trị `verified` (CLAUDE.md quy tắc 3, hook `guard_verified.py`).
2. Về kỹ thuật, có thể thêm trường mới mà không chạm vào giá trị verified: `merge_new_fields` trong `tools/hf_fetch.py` làm đúng việc này, và commit `6f68d09` đã dùng nó để thêm trường per-layer. **Tuy nhiên hiện chưa có lệnh nào làm được việc này:** `hf_fetch.py` chưa suy ra `layer_types` từ `full_attention_interval`, nên chạy `profile --write` bây giờ không thêm được gì.
3. Kể cả khi tool đã sửa, chạy merge vẫn đổi cách engine xử lý model mà chưa ai duyệt:
   - engine dùng `layer_types` bất kể `attention` là gì, nên KV giảm 4 lần và trạng thái hồi quy xuất hiện;
   - `architecture.attention` vẫn là `gqa`, mâu thuẫn với `layer_types`;
   - `qwen3_next` chưa có golden case. Nếu hồ sơ được profile lại thành `hybrid`, `engine_supported` sẽ thành `false` (xem `engine/supported.json` → `model_types_with_golden_case`) và model bị ẩn khỏi UI.

   Những thay đổi này cần người duyệt và engine-engineer.

## Các bước đề xuất

1. **Sửa tool** (`tools/hf_fetch.py`): khi `model_type == "qwen3_next"`, config không có `layer_types` và có `full_attention_interval`, suy ra `layer_types` theo đúng code transformers ở trên. Trường này dùng `method: "derived"`, có 2 nguồn (config.json đã ghim + file transformers ở commit `71365fe…`) và `derived_from` ghi lại công thức. Nếu thiếu `full_attention_interval`, không dùng mặc định 4 mà ghi `BLOCKER` (cùng cách xử lý với gemma4). Thêm unit test trong `tools/tests`.
2. **Golden case** (agent `engine-engineer`, lệnh `/add-architecture qwen3_next`): tạo case `formula` cho qwen3_next với 48 layer, kv=2, head_dim=256, kết quả mong đợi 6 442 450 944 B ở 262k f16 và 79 036 416 B trạng thái hồi quy. Sau đó thêm `qwen3_next` vào `model_types_with_golden_case`.
3. **Profile lại** ba repo (cùng revision). Sau bước 1–2, có hai cách:
   - chạy `uv run python3 tools/hf_fetch.py profile Qwen/<repo> --write`. `merge_new_fields` chỉ thêm `layer_types` (provisional) và hạ record về `provisional`, nhưng `architecture.attention` vẫn giữ `gqa`; hoặc
   - người duyệt chấp nhận đổi `architecture.attention` → `hybrid` (đặt `FITLENS_ALLOW_VERIFIED_EDIT=1` trong phiên của người duyệt).
4. Chạy `tools/verify_hf.py` cho ba file, rồi `tools/promote.py`. Sau đó chạy `tools/accuracy.py` và `tools/build_ui_data.py` để kiểm tra view 1–5.
5. **Trong lúc chờ**: người duyệt cân nhắc xem có nên tạm ẩn ba model khỏi UI hoặc gắn cảnh báo hay không, vì số KV hiện đang bị thổi lên gấp 4.
