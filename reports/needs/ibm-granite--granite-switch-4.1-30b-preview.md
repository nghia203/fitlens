# ibm-granite/granite-switch-4.1-30b-preview

- Blocker: `head_dim` không có trong config và không đo được từ shape tensor (hf_fetch.py).
- Không suy từ hidden_size / num_heads. Giữ `candidate`.
- Cần: tác giả công bố head_dim, hoặc tool hiểu tensor `model.switch.*` của kiến trúc switch.
- Pin: ff87bdee615a296d6e2f9e2828583aa46e661a92
