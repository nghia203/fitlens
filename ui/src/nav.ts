// The page list and the query string carried between views (pure, no DOM; tested in ui/test/nav.test.ts). Used by the app in web/.
import { TITLE as fit } from "./fitbar.ts";
import { TITLE as curve } from "./curve.ts";
import { TITLE as layers } from "./layers.ts";
import { TITLE as gpugrid } from "./gpugrid.ts";
import { TITLE as matrix } from "./matrix.ts";
import { TITLE as serve } from "./serve.ts";
import { TITLE as roofline } from "./roofline.ts";
import { TITLE as compare } from "./compare.ts";
import { TITLE as find } from "./finder.ts";
import { TITLE as game } from "./game.ts";
import { t } from "./i18n.ts";

// [file, the question the page answers (its h1, the card title on home), short name for the sidebar, Lucide icon]
export const PAGES = () => [
  ["index.html", t("Trang chủ", "Home"), t("Trang chủ", "Home"), "gauge"], ["fit.html", fit(), t("Kiểm tra cấu hình", "Check a setup"), "gauge"],
  ["find.html", find(), t("Máy tôi chạy được gì", "What can I run"), "search"],
  ["curve.html", curve(), t("Context tối đa", "Max context"), "trending-up"], ["layers.html", layers(), t("Theo từng layer", "Layer by layer"), "layers"],
  ["gpugrid.html", gpugrid(), t("Nhiều GPU · offload", "Multi-GPU · offload"), "server"], ["matrix.html", matrix(), t("Chọn quant", "Pick a quant"), "grid-3x3"],
  ["serve.html", serve(), t("Phục vụ · vLLM", "Serving · vLLM"), "users"], ["roofline.html", roofline(), t("Tốc độ · roofline", "Speed · roofline"), "zap"],
  ["compare.html", compare(), t("So sánh cấu hình", "Compare setups"), "columns-2"],
  ["game.html", game(), game(), "gamepad-2"], // not a view of the config: a game on the same numbers
] as const;
// The line under each view's h1 (same text as the page's meta description), so the router can draw the head without the page's HTML.
export const DESC = (): Record<string, string> => ({
  "find.html": t("Chọn phần cứng của bạn: mọi model chạy vừa, với mức quant tốt nhất, context dài nhất và tốc độ ước tính.", "Pick your hardware: every model that fits, with the best quant, the longest context and the estimated speed."),
  "fit.html": t("Model có chạy vừa GPU của bạn không, và VRAM bị chia ra sao giữa trọng số, KV cache và trạng thái.", "Does the model fit your GPU, and how is the VRAM split between weights, KV cache and state."),
  "curve.html": t("Bạn có thể đọc/viết dài tới đâu trước khi hết bộ nhớ — kèm cả mức dao động của ước lượng.", "How long you can read/write before memory runs out — with the estimate's spread."),
  "layers.html": t("Mỗi layer của model chiếm bao nhiêu bộ nhớ, và chiếm vào việc gì.", "How much memory each layer of the model takes, and for what."),
  "gpugrid.html": t("Model quá lớn cho một card? Xem cách chia qua nhiều GPU hoặc đẩy bớt layer sang RAM.", "Model too big for one card? See how it splits across GPUs or offloads layers to RAM."),
  "matrix.html": t("Một bảng cho thấy mỗi mức quant ở mỗi độ dài context có chạy vừa không.", "One table showing whether each quant fits at each context length."),
  "serve.html": t("Cho nhiều người dùng cùng lúc bằng vLLM: sau khi trừ trọng số và phần hao, còn bao nhiêu chỗ cho KV cache.", "Many users at once with vLLM: after the weights and overhead, how much room is left for the KV cache."),
  "roofline.html": t("Ước tính tốc độ sinh chữ (token/giây) theo context, và mỗi token tốn thời gian ở đâu.", "Estimated generation speed (tokens/second) by context, and where each token's time goes."),
  "compare.html": t("Đặt tối đa 3 cấu hình cạnh nhau để so. Chỗ nào khác cấu hình đã ghim sẽ có viền đứt.", "Put up to 3 setups side by side. What differs from the pinned setup gets a dashed border."),
  "game.html": t("Nạp model cho đầy VRAM, càng sát càng nhiều điểm. Tràn là OOM (out of memory, hết bộ nhớ): mất cả vòng.", "Load models until the VRAM is full: the closer, the more points. Overflow is OOM (out of memory): the round is lost."),
});
// Sidebar groups of the design: memory, choice, performance; then the game.
export const GROUPS = (): [string, string[]][] => [
  [t("Bộ nhớ", "Memory"), ["fit.html", "curve.html", "layers.html", "gpugrid.html"]],
  [t("Lựa chọn", "Choice"), ["find.html", "matrix.html", "compare.html"]],
  [t("Hiệu năng", "Performance"), ["serve.html", "roofline.html"]],
  [t("Chơi", "Play"), ["game.html"]],
];

// `theme` is gone (one dark theme); an old link that still has it is read without error and the key is dropped.
const SHARED = ["model", "hw", "quant", "kv", "ctx", "seq", "ub", "swa", "nku", "ngpu", "unit"];

// The query a view writes about itself replaces the saved one, but a view does not know every option (vLLM's view has no quant, -ub or
// --swa-full; compare has no kv or sequences). Those keep their last values instead of snapping back to the defaults.
const KEEP = ["quant", "kv", "seq", "ub", "swa", "nku"];
export function mergeQuery(next: string, prev: string): string {
  const q = new URLSearchParams(next), old = new URLSearchParams(prev);
  for (const k of KEEP) if (!q.has(k) && old.has(k)) q.set(k, old.get(k)!);
  const s = q.toString();
  return s ? `?${s}` : "";
}

// Query string for `page`, built from the current one. Compare packs model,hw,quant,ctx[,ngpu] into `c`; the GPU grid lists `gpus`, `ngpu` of
// `hw` going in. The way back is the grid's: it writes hw and ngpu itself (stackOf, gpugrid.ts), as a stale `gpus` cannot be told apart.
export function carry(from: URLSearchParams, page: string): URLSearchParams {
  const s = new URLSearchParams(from);
  const c = s.getAll("c");
  if (c.length) {
    const [model, hw, quant, ctx, ngpu] = (c[Number(s.get("pin")) || 0] ?? c[0]).split(",");
    Object.entries({ model, hw, quant, ctx }).forEach(([k, v]) => v && s.set(k, v));
    if (Number(ngpu) > 1) s.set("ngpu", ngpu); else s.delete("ngpu"); // the column's count, 1 when it has none
  }
  if (!s.get("hw") && s.get("gpus")) s.set("hw", s.get("gpus")!.split(",")[0]);
  const out = new URLSearchParams();
  for (const k of SHARED) if (s.get(k)) out.set(k, s.get(k)!);
  if (page === "compare.html") {
    const keep = ["unit"].filter((k) => out.get(k)).map((k) => [k, out.get(k)!]);
    const cfg = ["model", "hw", "quant", "ctx"].map((k) => out.get(k) ?? "");
    if (Number(out.get("ngpu")) > 1) cfg.push(out.get("ngpu")!);
    return new URLSearchParams(cfg.some(Boolean) ? [["c", cfg.join(",")], ...keep] : keep);
  }
  if (page === "gpugrid.html" && out.get("hw") && !s.get("gpus")) out.set("gpus", Array(Math.floor(Number(out.get("ngpu"))) || 1).fill(out.get("hw")).join(","));
  if (page === "gpugrid.html" && s.get("gpus")) out.set("gpus", s.get("gpus")!);
  return out;
}
