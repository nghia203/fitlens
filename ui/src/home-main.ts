// Home page: pick a model and hardware once, then open any of the views with that choice carried over.
import type { UiData } from "./fitbar.ts";
import { PAGES, carry } from "./nav.ts";
import { fillSelect, familyOf, vendorGroup } from "./picker.ts";
import { applyTheme } from "./theme.ts";

const ABOUT: Record<string, string> = {
  "fit.html": "VRAM chia thế nào giữa trọng số, KV cache và state, và có vừa không.",
  "curve.html": "Context dài nhất chạy được trước khi hết bộ nhớ.",
  "layers.html": "Từng layer giữ bao nhiêu KV cache hoặc state.",
  "gpugrid.html": "Chia model qua nhiều GPU hoặc offload sang RAM.",
  "matrix.html": "So các mức quant trên cùng một phần cứng.",
  "serve.html": "Số người dùng phục vụ đồng thời với vLLM.",
  "roofline.html": "Tốc độ decode ước lượng và nút thắt.",
  "compare.html": "Đặt nhiều cấu hình cạnh nhau.",
};
const $ = (id: string) => document.getElementById(id)!;
const data: UiData = await (await fetch(new URL("./data.json", import.meta.url))).json();

// site.js has already put the stored query back into the URL if this tab has one; replaceState below stores it again and clears the bar.
const q = new URLSearchParams(location.search || sessionStorage.getItem("fitlens:q") || "");
const pick = (key: string, ids: string[]) => (ids.includes(q.get(key) ?? "") ? q.get(key)! : ids[0]);
const cfg = { model: pick("model", data.models.map((m) => m.id)), hw: pick("hw", data.hardware.map((h) => h.id)) };
const dark = q.get("theme") === "dark" || (!q.get("theme") && matchMedia("(prefers-color-scheme: dark)").matches);
applyTheme(dark ? "dark" : "light", document.documentElement);

const cards = PAGES.filter(([href]) => href !== "index.html").map(([href, title]) => {
  const a = Object.assign(document.createElement("a"), { href });
  a.append(Object.assign(document.createElement("b"), { textContent: title }), Object.assign(document.createElement("span"), { textContent: ABOUT[href] ?? "" }));
  const li = document.createElement("li");
  li.append(a);
  return [href, a, li] as const;
});
$("cards").append(...cards.map(([, , li]) => li));
function sync() {
  q.set("model", cfg.model);
  q.set("hw", cfg.hw);
  history.replaceState(null, "", `?${q}`);
  for (const [href, a] of cards) { const s = carry(q, href).toString(); a.href = href + (s ? `?${s}` : ""); }
}

const tag = (status: string) => (status === "provisional" ? " (chưa xác minh)" : "");
fillSelect($("model") as HTMLSelectElement, data.models.map((m) => ({ id: m.id, label: m.id + tag(m.status), group: familyOf(m.id) })), cfg.model, (v) => { cfg.model = v; sync(); });
fillSelect($("hw") as HTMLSelectElement, data.hardware.map((h) => ({ id: h.id, label: h.name + tag(h.status), group: vendorGroup(h.vendor) })), cfg.hw, (v) => { cfg.hw = v; sync(); });
$("stats").firstElementChild!.textContent =
  `${data.models.length} model, ${data.hardware.length} phần cứng; ${data.models.filter((m) => m.status === "verified").length} model đã xác minh nguồn, phần còn lại ghi rõ "chưa xác minh".`;
sync();
