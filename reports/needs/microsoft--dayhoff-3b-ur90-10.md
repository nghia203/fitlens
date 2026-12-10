# microsoft/Dayhoff-3b-UR90-10

- Blocker: `head_dim` không có trong config và không đo được từ shape tensor (hf_fetch.py).
- Không suy từ hidden_size / num_heads. Giữ `candidate`.
- Cần: tác giả công bố head_dim, hoặc tool hỗ trợ kiến trúc này (model dạng MoE, 16 expert, top-2).
- Pin: add40ce94c03b6974121db055fe3285c684cdb4d
