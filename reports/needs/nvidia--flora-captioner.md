# nvidia/Flora-Captioner

- Trạng thái: `candidate` (ẩn), chưa lên `provisional`.
- BLOCKER: header safetensors có dtype đóng gói `U8`; số phần tử tensor không bằng số tham số nên không đọc được số tham số thật từ file.
- Cần: `tools/hf_fetch.py` hiểu dtype đóng gói (ví dụ 4-bit trong U8) hoặc cung cấp số tham số từ nguồn khác có thể kiểm chứng. Không sửa tay giá trị.
- Revision đã ghim: 95afc201c57aef375f158a8f9b8a1c355519088b
