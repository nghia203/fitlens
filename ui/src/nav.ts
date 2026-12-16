// Pure part of the site nav (no DOM): the page list and the query string carried between views. Shared by site.ts and the home page.
import { TITLE as fit } from "./fitbar.ts";
import { TITLE as curve } from "./curve.ts";
import { TITLE as layers } from "./layers.ts";
import { TITLE as gpugrid } from "./gpugrid.ts";
import { TITLE as matrix } from "./matrix.ts";
import { TITLE as serve } from "./serve.ts";
import { TITLE as roofline } from "./roofline.ts";
import { TITLE as compare } from "./compare.ts";

// [file, the question the page answers (its h1, the card title on home), short name for the sidebar, Lucide icon]
export const PAGES = [
  ["index.html", "Trang chủ", "Trang chủ", "gauge"], ["fit.html", fit, "Kiểm tra cấu hình", "gauge"], ["curve.html", curve, "Context tối đa", "trending-up"],
  ["layers.html", layers, "Theo từng layer", "layers"], ["gpugrid.html", gpugrid, "Nhiều GPU · offload", "server"], ["matrix.html", matrix, "Chọn quant", "grid-3x3"],
  ["serve.html", serve, "Phục vụ · vLLM", "users"], ["roofline.html", roofline, "Tốc độ · roofline", "zap"], ["compare.html", compare, "So sánh cấu hình", "columns-2"],
] as const;
// The line under each view's h1 (same text as the page's meta description), so the router can draw the head without the page's HTML.
export const DESC: Record<string, string> = {
  "fit.html": "Model có chạy vừa GPU của bạn không, và VRAM bị chia ra sao giữa trọng số, KV cache và trạng thái.",
  "curve.html": "Bạn có thể đọc/viết dài tới đâu trước khi hết bộ nhớ — kèm cả mức dao động của ước lượng.",
  "layers.html": "Mỗi layer của model chiếm bao nhiêu bộ nhớ, và chiếm vào việc gì.",
  "gpugrid.html": "Model quá lớn cho một card? Xem cách chia qua nhiều GPU hoặc đẩy bớt layer sang RAM.",
  "matrix.html": "Một bảng cho thấy mỗi mức quant ở mỗi độ dài context có chạy vừa không.",
  "serve.html": "Cho nhiều người dùng cùng lúc bằng vLLM: sau khi trừ trọng số và phần hao, còn bao nhiêu chỗ cho KV cache.",
  "roofline.html": "Ước tính tốc độ sinh chữ (token/giây) theo context, và mỗi token tốn thời gian ở đâu.",
  "compare.html": "Đặt tối đa 3 cấu hình cạnh nhau để so. Chỗ nào khác cấu hình đã ghim sẽ có viền đứt.",
};
// Sidebar groups of the design: memory, choice, performance.
export const GROUPS: [string, string[]][] = [
  ["Bộ nhớ", ["fit.html", "curve.html", "layers.html", "gpugrid.html"]],
  ["Lựa chọn", ["matrix.html", "compare.html"]],
  ["Hiệu năng", ["serve.html", "roofline.html"]],
];

// `theme` is gone (one dark theme); an old link that still has it is read without error and the key is dropped.
const SHARED = ["model", "hw", "quant", "kv", "ctx", "seq", "ub", "swa", "nku", "unit"];

// The query a view writes about itself replaces the saved one, but a view does not know every option (vLLM's view has no quant, -ub or
// --swa-full; compare has no kv or sequences). Those keep their last values instead of snapping back to the defaults.
const KEEP = ["quant", "kv", "seq", "ub", "swa", "nku"];
export function mergeQuery(next: string, prev: string): string {
  const q = new URLSearchParams(next), old = new URLSearchParams(prev);
  for (const k of KEEP) if (!q.has(k) && old.has(k)) q.set(k, old.get(k)!);
  const s = q.toString();
  return s ? `?${s}` : "";
}

// Query string for `page`, built from the current one. Compare packs model,hw,quant,ctx into `c`; the GPU grid lists `gpus`.
export function carry(from: URLSearchParams, page: string): URLSearchParams {
  const s = new URLSearchParams(from);
  const c = s.getAll("c");
  if (c.length) {
    const [model, hw, quant, ctx] = (c[Number(s.get("pin")) || 0] ?? c[0]).split(",");
    Object.entries({ model, hw, quant, ctx }).forEach(([k, v]) => v && s.set(k, v));
  }
  if (!s.get("hw") && s.get("gpus")) s.set("hw", s.get("gpus")!.split(",")[0]);
  const out = new URLSearchParams();
  for (const k of SHARED) if (s.get(k)) out.set(k, s.get(k)!);
  if (page === "compare.html") {
    const keep = ["unit"].filter((k) => out.get(k)).map((k) => [k, out.get(k)!]);
    const cfg = ["model", "hw", "quant", "ctx"].map((k) => out.get(k) ?? "");
    return new URLSearchParams(cfg.some(Boolean) ? [["c", cfg.join(",")], ...keep] : keep);
  }
  if (page === "gpugrid.html" && out.get("hw") && !s.get("gpus")) out.set("gpus", out.get("hw")!);
  if (page === "gpugrid.html" && s.get("gpus")) out.set("gpus", s.get("gpus")!);
  return out;
}
