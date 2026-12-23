// The meta description of each page (the old ui/*.html heads), for search results and link previews.
import { t } from "./core.ts";
export const META = (): Record<string, string> => ({
  "index.html": t("Chọn model và phần cứng, xem VRAM chia thế nào giữa trọng số, KV cache và trạng thái, và đổi ra sao theo context, batch và độ chính xác. Mỗi con số có nguồn và dải sai số.", "Pick a model and hardware, see how VRAM splits between weights, KV cache and state, and how it changes with context, batch and precision. Every number has a source and an error range."),
  "find.html": t("Nhập GPU hoặc chip của bạn, xem mọi model LLM chạy vừa: quant tốt nhất, context tối đa và tốc độ ước tính.", "Enter your GPU or chip and see every LLM that fits: the best quant, the longest context and the estimated speed."),
  "fit.html": t("VRAM chia thế nào giữa trọng số, KV cache và trạng thái — và có vừa không.", "How VRAM splits between weights, KV cache and state — and whether it fits."),
  "curve.html": t("Context dài nhất chạy được trước khi hết bộ nhớ — đọc theo cả dải sai số.", "The longest context that runs before memory runs out — read across the whole error range."),
  "layers.html": t("Từng layer giữ bao nhiêu trọng số, KV cache hoặc trạng thái.", "How much weight, KV cache or state each layer holds."),
  "gpugrid.html": t("Chia model qua nhiều GPU hoặc đẩy một phần layer sang RAM — mỗi thiết bị một thanh.", "Split a model across GPUs or offload some layers to RAM — one bar per device."),
  "matrix.html": t("So mọi mức quant với mọi độ dài context trên cùng một phần cứng.", "Every quant against every context length on the same hardware."),
  "serve.html": t("Số người dùng đồng thời với vLLM: trọng số, overhead, rồi phần còn lại thành pool KV (PagedAttention).", "Concurrent users with vLLM: weights, overhead, and the rest becomes the KV pool (PagedAttention)."),
  "roofline.html": t("Tốc độ decode ước lượng theo context, và thời gian mỗi token tiêu vào đâu.", "Estimated decode speed by context, and where each token's time goes."),
  "compare.html": t("Đặt tối đa 3 cấu hình cạnh nhau trên cùng một thang đo. Thông số khác cấu hình ghim có viền đứt.", "Up to 3 setups side by side on one scale. What differs from the pinned setup gets a dashed border."),
  "game.html": t("Game mỗi ngày về VRAM: nạp các model LLM vào một card đồ hoạ cho thật đầy mà không tràn. Năm card, mọi người cùng một bộ bài, dung lượng lấy từ engine của FitLens.", "A daily VRAM game: load LLMs into a graphics card until it is as full as you dare, without overflowing. Five cards, the same deal for everyone, sizes from the FitLens engine."),
});
