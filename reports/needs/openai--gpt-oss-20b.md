# openai/gpt-oss-20b: blocker

Revision: 6cee5e81ee83917806bbde320786a8fb61efebee. Trạng thái: `candidate`.

Blocker từ `tools/hf_fetch.py profile`:

- Header safetensors có dtype đóng gói `U8`: số phần tử không bằng số tham số.
- Tham số theo header (11956805184) lệch Hub API (20914757184) 42,83%.
- Engine chưa hỗ trợ `attention=hybrid` cho `model_type=gpt_oss` (chưa có golden case).

Ghi chú khác: MoE, `params_active` chưa được tự suy ra.

Cần: `engine-engineer` (`/add-architecture gpt_oss`) và sửa cách đếm tham số cho dtype đóng gói trong tool. Không sửa giá trị bằng tay.
