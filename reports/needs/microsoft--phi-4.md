# microsoft/phi-4: blocker

Trạng thái: `candidate`.

Blocker từ `tools/hf_fetch.py profile`:

- `head_dim` không có trong config và không đo được từ shape tensor.

Không suy `head_dim` từ `hidden_size / num_attention_heads`. Cần người duyệt hoặc nguồn chính thức cho `head_dim`.
