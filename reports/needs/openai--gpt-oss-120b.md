# openai/gpt-oss-120b: blocker

Revision: b5c939de8f754692c1647ca79fbf85e8c1e70f8a. Trạng thái: `candidate`.

Blocker từ `tools/hf_fetch.py profile`:

- Header safetensors có dtype đóng gói `U8`: số phần tử không bằng số tham số.
- Tham số theo header (63081444672) lệch Hub API (116829156672) 46,01%.
- Engine chưa hỗ trợ `attention=hybrid` cho `model_type=gpt_oss` (chưa có golden case).

Ghi chú khác: MoE, `params_active` chưa được tự suy ra.

Cần: `engine-engineer` (`/add-architecture gpt_oss`) và sửa cách đếm tham số cho dtype đóng gói trong tool. Không sửa giá trị bằng tay.
