# google/gemma-4-26B-A4B-it-qat-q4_0-unquantized-assistant

Blocker: mọi layer dùng lại KV (model assistant/drafter). Cache KV thuộc về model đích, không dùng độc lập được. Cần quyết định cách mô hình hoá model drafter trước khi nâng lên provisional.
