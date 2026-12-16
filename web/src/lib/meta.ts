// The meta description of each page (the old ui/*.html heads), for search results and link previews.
export const META: Record<string, string> = {
  "index.html": "Chọn model và phần cứng, xem VRAM chia thế nào giữa trọng số, KV cache và trạng thái, và đổi ra sao theo context, batch và độ chính xác. Mỗi con số có nguồn và dải sai số.",
  "fit.html": "VRAM chia thế nào giữa trọng số, KV cache và trạng thái — và có vừa không.",
  "curve.html": "Context dài nhất chạy được trước khi hết bộ nhớ — đọc theo cả dải sai số.",
  "layers.html": "Từng layer giữ bao nhiêu trọng số, KV cache hoặc trạng thái.",
  "gpugrid.html": "Chia model qua nhiều GPU hoặc đẩy một phần layer sang RAM — mỗi thiết bị một thanh.",
  "matrix.html": "So mọi mức quant với mọi độ dài context trên cùng một phần cứng.",
  "serve.html": "Số người dùng đồng thời với vLLM: trọng số, overhead, rồi phần còn lại thành pool KV (PagedAttention).",
  "roofline.html": "Tốc độ decode ước lượng theo context, và thời gian mỗi token tiêu vào đâu.",
  "compare.html": "Đặt tối đa 3 cấu hình cạnh nhau trên cùng một thang đo. Thông số khác cấu hình ghim có viền đứt.",
};
