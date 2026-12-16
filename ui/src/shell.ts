// App shell of the eight views (design "03 · Desktop" / "04 · Mobile"): top bar with ⌘K, sidebar in three groups with the data card, the shared
// config bar, the Inspector ("receipt") panel, toast, and the phone tab bar. Views call mountApp() and give it their config bar spec.
import type { Verdict } from "../../engine/src/fit.ts";
import type { KvDtype } from "../../engine/src/memory.ts";
import { type ModelRec, type UiData, type Unit } from "./fitbar.ts";
import { GROUPS, PAGES, carry, mergeQuery } from "./nav.ts";
import { parseAsk } from "./ask.ts";
import {
  $, badge, btn, closePop, ctxLabel, ctxSlider, DEFAULTS, el, FEATURED, field, HW_TABS, hwItems, icon, logo, modelItems, modelName, popover, quickFit, segmented,
  selectBox, shortHw, modelLogo, modelMeta, hwMeta, type PickItem, picker,
} from "./kit.ts";

export const GITHUB = "https://github.com/nghia203/fitlens";
export const METHOD = `${GITHUB}/blob/main/docs/data-policy.md`;

// ───────── URL state ─────────
// Views keep their state in the query string. It is kept out of the address bar: it goes to sessionStorage (per tab), and links / reloads bring it
// back. A link that arrives with a query (shared, or a nav click) is read by the view first, which then strips it.
const KEY = "fitlens:q";
export const stored = () => new URLSearchParams(typeof location === "undefined" ? "" : location.search || sessionStorage.getItem(KEY) || "");
const replace = typeof document === "undefined" ? null : history.replaceState.bind(history);
if (replace) {
  history.replaceState = (data, title, url) => {
    const u = url == null ? null : new URL(String(url), location.href);
    if (!u?.search) return replace(data, title, url);
    sessionStorage.setItem(KEY, mergeQuery(u.search, sessionStorage.getItem(KEY) ?? ""));
    return replace(data, title, u.pathname + u.hash);
  };
}
// A page opened (or revisited with Back) without a query takes the saved config, as a link from another view would carry it.
export function restoreQuery(here?: string) {
  if (!replace || location.search || !sessionStorage.getItem(KEY)) return;
  const q = carry(stored(), here ?? (location.pathname.split("/").pop() || "index.html")).toString();
  if (q) replace(null, "", `${location.pathname}?${q}`);
}
restoreQuery();
// How the palette leaves for another view: a full page load, unless the router (router.ts) takes over.
export const nav = { go: (url: string) => { location.href = url; } };
export const hrefFor = (page: string, q: URLSearchParams = stored()) => {
  const s = carry(q, page).toString();
  return (page === "index.html" ? "./" : page) + (s ? `?${s}` : "");
};

// ───────── config bar spec ─────────
export type FieldKey = "model" | "hw" | "quant" | "ctx" | "kv";
export interface ConfigState { model?: string; hw?: string; quant?: string; ctx?: number; kv?: string }
export interface Adv { label: string; value: string; min?: number; max?: number; step?: string; placeholder?: string; onSet: (v: string) => void; mono?: boolean; text?: boolean; checkbox?: boolean } // checkbox: value "1" = checked, onSet gets "1" or "0"
export interface ConfigSpec {
  cfg: ConfigState;
  fields: FieldKey[];
  models?: ModelRec[];
  quants?: { id: string; label: string; title?: string }[];
  kvs?: string[];
  kvFixed?: string; // KV is fixed by the view: why
  verdicts?: boolean; // verdict badges in the hardware / model lists (needs model, hw, quant, ctx)
  extra?: () => HTMLElement[];
  advanced?: () => Adv[];
  advancedNote?: string;
  onChange: () => void;
}

export interface App {
  unit: Unit;
  data: UiData | null;
  setData(d: UiData): void;
  config(spec: ConfigSpec): void;
  refresh(): void;
  inspect(o: { title: string; body: Node[]; onClose?: () => void }): void;
  closeInspector(silent?: boolean): void;
  inspecting(): boolean;
  toast(msg: string): void;
  copyLink(): void;
  onUnit(fn: () => void): void;
}

// One shell for the whole session: the first mountApp builds it, later calls (a view of the one-page app) only switch its page.
let shell: { app: App; setPage(page: string): void; reset(): void } | null = null;
export function beginView(page: string) { shell?.reset(); shell?.setPage(page); }

export function mountApp(initial: string): App {
  if (shell) { shell.setPage(initial); return shell.app; }
  let page = initial;
  const titleOf = (p: string) => PAGES.find((x) => x[0] === p)?.[2] ?? "FitLens";
  const q0 = stored();
  const unitFns: (() => void)[] = [];
  let spec: ConfigSpec | null = null;
  let closeFn: (() => void) | undefined;
  let lastFocus: HTMLElement | null = null;

  const app: App = {
    unit: q0.get("unit") === "GiB" ? "GiB" : "GB",
    data: null,
    setData(d) { app.data = d; drawSidebarData(); },
    config(s) { spec = s; drawConfig(); },
    refresh() { drawConfig(); },
    inspect({ title, body, onClose }) {
      const prev = closeFn;
      closeFn = onClose;
      if (prev && prev !== onClose) prev();
      if (insp.hidden) lastFocus = document.activeElement as HTMLElement;
      insp.replaceChildren(el("div", { className: "insp-head" }, icon("scan-search"), el("h2", { id: "insp-title", textContent: `Chi tiết · ${title}` }),
        btn(null, { kind: "ghost s", ic: "x", title: "Đóng (Esc)", onclick: () => app.closeInspector() })), el("div", { className: "insp-body" }, ...body));
      insp.hidden = false;
      insp.scrollTop = 0;
      document.body.classList.add("insp-open");
      if (innerWidth < 1280) (insp.querySelector(".insp-head button") as HTMLElement)?.focus();
    },
    closeInspector(silent = false) {
      if (insp.hidden) return;
      insp.hidden = true;
      document.body.classList.remove("insp-open");
      const f = closeFn;
      closeFn = undefined;
      if (!silent) f?.();
      if (innerWidth < 1280) lastFocus?.focus();
    },
    inspecting: () => !insp.hidden,
    toast(msg) {
      document.querySelector(".toast")?.remove();
      const t = el("div", { className: "toast", role: "status" }, icon("check"), msg);
      document.body.append(t);
      setTimeout(() => t.remove(), 2000);
    },
    copyLink() {
      const s = stored().toString();
      navigator.clipboard.writeText(location.origin + location.pathname + (s ? `?${s}` : "")).then(() => app.toast("Đã sao chép liên kết"), () => app.toast("Không sao chép được"));
    },
    onUnit(fn) { unitFns.push(fn); },
  };

  // ── top bar ──
  const unitSeg = () => segmented([{ id: "GB", label: "GB", title: "10⁹ byte" }, { id: "GiB", label: "GiB", title: "2³⁰ byte" }], app.unit,
    (u) => { if (u === app.unit) return; app.unit = u as Unit; unitBox.replaceChildren(unitSeg()); (unitBox.querySelector("[aria-checked=true]") as HTMLElement).focus(); unitFns.forEach((f) => f()); },
    { sans: true, small: true, label: "Đơn vị bộ nhớ" });
  const unitBox = el("span", {}, unitSeg());
  const cmd = el("button", { type: "button", className: "cmd", "aria-label": "Tìm hoặc hỏi (Ctrl K)", onclick: () => openPalette() },
    icon("search"), el("span", { textContent: "Tìm model, phần cứng — hoặc hỏi “Gemma 4 31B trên 4090?”" }), el("span", { className: "kbd", textContent: "⌘" }), el("span", { className: "kbd", textContent: "K" }));
  const top = el("header", { className: "topbar" },
    el("div", { className: "brand" }, logo(hrefFor("index.html"))),
    el("div", { className: "m-title", textContent: titleOf(page) }),
    cmd,
    el("div", { className: "end" }, unitBox, btn("Chia sẻ", { ic: "link", onclick: () => app.copyLink() }), btn("GitHub", { kind: "ghost", icR: "arrow-up-right", href: GITHUB }),
      el("span", { className: "m-only" }, btn(null, { kind: "ghost", ic: "search", title: "Tìm hoặc hỏi", onclick: () => openPalette() })),
      el("span", { className: "m-only" }, btn(null, { kind: "ghost", ic: "link", title: "Sao chép liên kết", onclick: () => app.copyLink() }))));

  // ── sidebar ──
  const navLinks: [string, HTMLAnchorElement][] = [];
  const nav = el("nav", { className: "nav", "aria-label": "Các view" }, ...GROUPS.map(([g, pages]) => el("div", { className: "nav-sec" },
    el("span", { className: "nav-group", textContent: g }),
    ...pages.map((p) => {
      const row = PAGES.find((x) => x[0] === p)!;
      const a = el("a", { className: "nav-item", href: p, title: row[1] }, icon(row[3]), el("span", { textContent: row[2] }));
      if (p === page) a.setAttribute("aria-current", "page");
      navLinks.push([p, a]);
      return a;
    }))));
  const dataCard = el("div", { className: "card raised data-card" });
  const side = el("aside", { className: "sidebar" }, nav, el("div", { style: "display:flex;flex-direction:column;gap:12px" }, dataCard,
    el("div", { className: "side-foot" }, el("span", { textContent: "Mã nguồn mở" }), el("a", { href: GITHUB, textContent: "GitHub", style: "color:inherit" }))));
  // Links carry the current config; the URL changes with replaceState, so read it when a link is about to be used.
  const refreshLinks = () => { for (const [p, a] of navLinks) a.href = hrefFor(p); (top.querySelector(".logo") as HTMLAnchorElement).href = hrefFor("index.html"); };
  for (const ev of ["pointerover", "focusin", "click"]) document.addEventListener(ev, (e) => { if ((e.target as Element).closest?.("a[href]")) refreshLinks(); }, { capture: true });
  function drawSidebarData() {
    const d = app.data!;
    let newest = "";
    for (const r of [...d.models, ...d.hardware]) for (const f of Object.values(r.fields)) for (const s of f.sources ?? []) if (s.retrieved_at > newest) newest = s.retrieved_at;
    const date = newest ? newest.slice(0, 10).split("-").reverse().join("/") : "";
    const e = d.relErr.value, pct = typeof e === "number" ? e : e.weights;
    dataCard.replaceChildren(el("div", { className: "row", style: "gap:8px" }, icon("database", 14), el("span", { className: "t-caption c-secondary", textContent: `Dữ liệu${date ? ` · ${date}` : ""}` })),
      el("div", { className: "nums" }, ...[[d.models.length, "model"], [d.hardware.length, "phần cứng"], [`±${Math.round(pct * 100)}%`, "sai số"]].map(([n, l]) =>
        el("div", {}, el("b", { textContent: String(n) }), el("span", { textContent: String(l) })))),
      el("a", { className: "t-caption", href: METHOD, style: "display:inline-flex;gap:4px;align-items:center" }, "Phương pháp & nguồn", icon("arrow-right", 12)));
  }

  // ── main, inspector, tab bar ──
  const main = document.querySelector("main")!;
  const bodyRow = main.querySelector(".body")!;
  const insp = el("aside", { className: "inspector", hidden: true, role: "complementary", "aria-labelledby": "insp-title" });
  bodyRow.append(insp);
  const bar = $("configbar");
  const summary = el("div", { className: "config-summary" });
  bar.before(summary);
  const TABS = [["fit.html", "gauge", "Kiểm tra"], ["curve.html", "trending-up", "Context"], ["matrix.html", "grid-3x3", "Quant"], ["compare.html", "columns-2", "So sánh"]];
  const tabLinks = TABS.map(([p, ic, l]) => { const a = el("a", { href: p }, icon(ic, 22), l); navLinks.push([p, a]); return a; });
  const more = el("button", { type: "button", "aria-label": "Các view khác", onclick: () => toggleNavSheet() }, icon("menu", 22), "Thêm");
  const tabbar = el("nav", { className: "tabbar", "aria-label": "Các view" }, ...tabLinks, more);
  const setPage = (p: string) => {
    page = p;
    (top.querySelector(".m-title") as HTMLElement).textContent = titleOf(p);
    for (const [href, a] of navLinks) { if (href === p) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); }
    if (TABS.some(([t]) => t === p)) more.removeAttribute("aria-current"); else more.setAttribute("aria-current", "page");
  };
  document.body.classList.add("app");
  document.body.prepend(top, side);
  document.body.append(tabbar);
  function toggleNavSheet() {
    const on = document.body.classList.toggle("nav-sheet");
    if (on) { const s = el("div", { className: "scrim nav-scrim", onclick: () => toggleNavSheet() }); document.body.append(s); (side.querySelector("[aria-current]") as HTMLElement)?.focus(); }
    else document.querySelector(".nav-scrim")?.remove();
  }

  document.addEventListener("keydown", (e) => {
    const typing = /^(INPUT|TEXTAREA|SELECT)$/.test((e.target as HTMLElement).tagName);
    if ((e.key === "k" || e.key === "K") && (e.metaKey || e.ctrlKey)) { e.preventDefault(); openPalette(); }
    else if (e.key === "/" && !typing && !document.querySelector(".palette")) { e.preventDefault(); openPalette(); }
    else if (e.key === "Escape" && !document.querySelector(".palette, .pop")) {
      if (bar.classList.contains("open")) closeSheet();
      else if (document.body.classList.contains("nav-sheet")) toggleNavSheet();
      else app.closeInspector();
    }
  });
  document.addEventListener("pointerdown", (e) => {
    if (innerWidth < 1280 && !insp.hidden && !insp.contains(e.target as Node) && !(e.target as Element).closest?.("[data-inspect], .pop, .palette")) app.closeInspector();
  });

  // ── config bar ──
  const closeSheet = () => { bar.classList.remove("open"); document.querySelector(".cfg-scrim")?.remove(); };
  function drawConfig() {
    if (!spec || !app.data) return;
    const d = app.data, s = spec, c = s.cfg;
    const focusKey = (document.activeElement as HTMLElement)?.closest?.("[data-f]")?.getAttribute("data-f");
    const changed = () => { drawConfig(); s.onChange(); };
    const fit = (over: ConfigState): Verdict | null => {
      if (!s.verdicts) return null;
      const m = over.model ?? c.model, h = over.hw ?? c.hw;
      if (!m || !h) return null;
      return quickFit(d, { model: m, hw: h, quant: c.quant ?? DEFAULTS.quant, kv: (c.kv ?? "f16") as KvDtype, ctx: c.ctx ?? DEFAULTS.ctx, seq: 1 })?.verdict ?? null;
    };
    const parts: HTMLElement[] = [];
    const tag = (f: string, e: HTMLElement) => { e.dataset.f = f; return e; };
    for (const k of s.fields) {
      if (k === "model") parts.push(tag("model", picker({ label: "Model", cls: "f-model", mono: true, value: c.model!, placeholder: "Tìm model…",
        items: modelItems(d, s.models ?? d.models, s.verdicts && c.hw ? (id) => fit({ model: id }) : undefined), sheetTitle: "Chọn model",
        sheetSub: () => (c.hw ? `Kết luận trên ${shortHw(d.hardware.find((h) => h.id === c.hw)!)} · ${c.quant ?? ""} · ${ctxLabel(c.ctx ?? DEFAULTS.ctx)}` : ""),
        onPick: (id) => { c.model = id; changed(); } })));
      if (k === "hw") parts.push(tag("hw", picker({ label: "Phần cứng", cls: "f-hw", value: c.hw!, placeholder: "Tìm GPU, chip…",
        items: hwItems(d, s.verdicts ? (id) => fit({ hw: id }) : undefined), tabs: HW_TABS, pinned: { label: "Phổ biến", ids: FEATURED }, sheetTitle: "Chọn phần cứng",
        sheetSub: () => (c.model ? `Kết luận cho ${modelName(c.model)} · ${c.quant ?? ""} · ${ctxLabel(c.ctx ?? DEFAULTS.ctx)}` : ""),
        onPick: (id) => { c.hw = id; changed(); } })));
      if (k === "quant") {
        const qs = s.quants ?? [...d.quants].sort((a, b) => (a.entry.value as number) - (b.entry.value as number))
          .map((x) => ({ id: x.id, label: x.id, title: `${x.entry.value} bit/trọng số${x.entry.status === "provisional" ? " · chưa xác minh" : ""}` }));
        parts.push(tag("quant", field("Quant trọng số", segmented(qs, c.quant!, (id) => { if (id !== c.quant) { c.quant = id; changed(); } }, { label: "Quant trọng số" }))));
      }
      if (k === "ctx") {
        const max = (d.models.find((m) => m.id === c.model)?.fields.max_context?.value as number | undefined) ?? 262144;
        parts.push(tag("ctx", field("Context", ctxSlider(c.ctx!, max, (n) => { c.ctx = n; changed(); }), "",
          el("span", { className: "ctx-val", textContent: `${ctxLabel(c.ctx!)} token` }))));
      }
      if (k === "kv") {
        const kvs = s.kvs ?? [];
        parts.push(tag("kv", field("KV", s.kvFixed ? selectBox([{ id: "f16", label: c.kv ?? "f16" }], "f16", () => {}, "KV dtype", true, s.kvFixed)
          : selectBox(kvs.map((x) => ({ id: x, label: x })), c.kv!, (v) => { c.kv = v; changed(); }, "KV dtype"))));
      }
    }
    parts.push(...(s.extra?.() ?? []));
    if (s.advanced) {
      const gear = btn(null, { ic: "sliders-horizontal", title: "Tuỳ chọn nâng cao" });
      gear.classList.add("l");
      gear.setAttribute("aria-haspopup", "dialog");
      gear.onclick = () => {
        if (gear.getAttribute("aria-expanded") === "true") return closePop();
        const form = el("form", { className: "pop-form", onsubmit: (e: Event) => e.preventDefault() },
          ...s.advanced!().map((a) => {
            if (a.checkbox) {
              const c = el("input", { type: "checkbox", checked: a.value === "1" });
              c.onchange = () => { a.onSet(c.checked ? "1" : "0"); drawConfig(); s.onChange(); };
              return el("label", { className: "field", style: "flex-direction:row;align-items:center;gap:8px;cursor:pointer" }, c, el("span", { className: "field-label", textContent: a.label }));
            }
            const i = el("input", { className: "input", type: a.text ? "text" : "number", value: a.value, placeholder: a.placeholder ?? "", step: a.step ?? "1",
              min: a.min != null ? String(a.min) : "", max: a.max != null ? String(a.max) : "" });
            i.onchange = () => { a.onSet(i.value); drawConfig(); s.onChange(); };
            return el("label", { className: "field" }, el("span", { className: "field-label", textContent: a.label }), i);
          }), s.advancedNote ? el("p", { className: "note", textContent: s.advancedNote }) : null);
        popover(gear, el("div", { style: "display:contents" }, el("div", { className: "pop-head" }, el("div", { className: "sheet-title" },
          el("div", { className: "t-h3", textContent: "Tuỳ chọn nâng cao" }), btn(null, { ic: "x", title: "Đóng", onclick: closePop })),
          el("span", { className: "field-label", textContent: "Tuỳ chọn nâng cao" })), form));
        (form.querySelector("input") as HTMLElement)?.focus();
      };
      parts.push(tag("adv", el("div", { className: "field" }, el("span", { className: "field-label", textContent: " ", "aria-hidden": "true" }), gear)));
    }
    bar.replaceChildren(el("div", { className: "sheet-head" }, el("span", { className: "grab" }),
      el("div", { className: "row", style: "justify-content:space-between" }, el("span", { className: "t-h3", textContent: "Cấu hình" }), btn(null, { ic: "x", title: "Đóng", onclick: closeSheet }))), ...parts);
    if (focusKey) (bar.querySelector(`[data-f="${focusKey}"] [aria-checked=true], [data-f="${focusKey}"] input, [data-f="${focusKey}"] select, [data-f="${focusKey}"] button`) as HTMLElement)?.focus();
    // Phone: the config as chips; "Sửa" opens the bar as a bottom sheet.
    const chips = s.fields.map((k) => k === "model" ? modelName(c.model!) : k === "hw" ? shortHw(d.hardware.find((h) => h.id === c.hw)!) : k === "quant" ? c.quant!
      : k === "ctx" ? ctxLabel(c.ctx!) : `KV ${c.kv ?? "f16"}`);
    summary.replaceChildren(el("div", { className: "row" }, el("span", { className: "field-label", textContent: "Cấu hình" }),
      el("button", { type: "button", className: "edit", textContent: "Sửa", onclick: () => {
        bar.classList.add("open");
        document.body.append(el("div", { className: "scrim cfg-scrim", style: "z-index:49", onclick: closeSheet }));
        (bar.querySelector("button, input") as HTMLElement)?.focus();
      } })), el("div", { className: "chips" }, ...chips.map((t) => el("span", { className: "chip", textContent: t }))));
  }

  // ── ⌘K palette ──
  function openPalette(initial = "") {
    if (document.querySelector(".palette")) return;
    const d = app.data;
    closePop();
    const prev = document.activeElement as HTMLElement;
    const input = el("input", { type: "text", value: initial, placeholder: "Hỏi: “qwen 35b 4090 32k”, “2x3090”, “so sánh”…", "aria-label": "Tìm hoặc hỏi",
      role: "combobox", "aria-expanded": "true", "aria-controls": "pal-list", autocomplete: "off", spellcheck: false });
    const list = el("div", { className: "palette-list", id: "pal-list", role: "listbox", "aria-label": "Kết quả" });
    const k = (t: string) => el("span", { className: "kbd", textContent: t });
    const box = el("div", { className: "palette-box", role: "dialog", "aria-modal": "true", "aria-label": "Tìm nhanh" },
      el("div", { className: "palette-in" }, icon("search", 20), input, el("button", { type: "button", className: "kbd", textContent: "esc", onclick: () => close(), "aria-label": "Đóng" })),
      list,
      el("div", { className: "palette-foot" }, k("↑"), k("↓"), "chọn", k("↵"), "áp dụng", k("tab"), "điền nốt",
        el("span", { className: "end", textContent: "Phân tích câu hỏi ngay trên máy · không gửi đi đâu" })));
    const wrap = el("div", { className: "palette", onclick: (e: Event) => { if (e.target === wrap) close(); } }, box);
    document.body.append(wrap);
    input.focus();
    type Item = { node: HTMLElement; go: () => void; fill?: string };
    let items: Item[] = [], active = 0;
    const close = () => { wrap.remove(); prev?.focus?.(); };

    const go = (p: string, set: Record<string, string | null>) => {
      const q = stored();
      for (const [key, v] of Object.entries(set)) if (v != null) q.set(key, v);
      close();
      nav.go(hrefFor(p, q));
    };
    const target = PAGES.some((p) => p[0] === page && page !== "index.html") ? page : "fit.html";
    const draw = () => {
      const groups: [string, Item[]][] = [];
      const cur = stored();
      if (!d) { list.replaceChildren(el("div", { className: "pop-empty", textContent: "Đang tải dữ liệu…" })); return; }
      const p = parseAsk(input.value, d.models, d.hardware, d.quants.map((x) => x.id), FEATURED);
      const base = { model: cur.get("model") ?? DEFAULTS.model, hw: cur.get("hw") ?? DEFAULTS.hw, quant: cur.get("quant") ?? DEFAULTS.quant, ctx: Number(cur.get("ctx")) || DEFAULTS.ctx };
      const has = <T extends { id: string }>(xs: T[], id: string, f: string) => (xs.some((x) => x.id === id) ? id : f);
      const want = { model: p.models[0] ?? has(d.models, base.model, d.models[0].id), hw: p.hw[0] ?? has(d.hardware, base.hw, d.hardware[0].id),
        quant: p.quant ?? has(d.quants, base.quant, d.quants[0].id), ctx: p.ctx ?? base.ctx };
      const verdictOf = (m: string, h: string) => {
        const max = d.models.find((x) => x.id === m)?.fields.max_context?.value as number | undefined;
        const r = quickFit(d, { model: m, hw: h, quant: want.quant, kv: "f16", ctx: max ? Math.min(max, want.ctx) : want.ctx, seq: 1 });
        return r?.verdict ?? null;
      };
      const row = (ico: Node, t: string, m: Node | string, v: Verdict | null, go: () => void, mono = false, cls = "", fill?: string): Item => ({
        node: el("button", { type: "button", role: "option", className: `p-item ${cls}`, tabIndex: -1, onclick: go },
          ico, el("span", { className: "grow" }, el("div", { className: `t${mono ? " mono" : ""}`, textContent: t }), el("div", { className: "m" }, m)), v ? badge(v) : null), go, fill });
      const hwName = (id: string) => shortHw(d.hardware.find((h) => h.id === id)!);
      if (p.models.length || p.hw.length || p.ctx || p.quant) {
        const mName = modelName(want.model).replace(/-/g, " ");
        const nG = p.gpus && p.gpus > 1 ? p.gpus : 0;
        const q = nG ? `${mName} có chạy trên ${nG}× ${hwName(want.hw)} với ${ctxLabel(want.ctx)} không?` : `${mName} có chạy trên ${hwName(want.hw)} với ${ctxLabel(want.ctx)} không?`;
        const set = { model: want.model, hw: want.hw, quant: want.quant, ctx: String(want.ctx), gpus: nG ? Array(nG).fill(want.hw).join(",") : null };
        groups.push(["", [row(el("span", { className: "p-ico accent" }, icon("sparkles")), q,
          el("span", {}, "Hiểu thành: ", el("code", { textContent: `${modelName(want.model)} · ${hwName(want.hw)}${nG ? ` ×${nG}` : ""} · ${want.quant} · ${ctxLabel(want.ctx)}` })),
          nG ? null : verdictOf(want.model, want.hw), () => go(nG ? "gpugrid.html" : target, set), false, "answer")]]);
      }
      const words = input.value.trim();
      const ms = (p.models.length ? p.models : words ? [] : [base.model, ...FEATURED.slice(0, 0)]).slice(0, 5).map((id) => d.models.find((m) => m.id === id)!).filter(Boolean);
      if (ms.length) groups.push([`Model · verdict trên ${hwName(want.hw)} · ${ctxLabel(want.ctx)}`, ms.map((m) =>
        row(el("span", { className: "p-ico" }, modelLogo(m.id)), modelName(m.id), modelMeta(m), verdictOf(m.id, want.hw), () => go(target, { model: m.id }), true, "",
          `${modelName(m.id)} ${hwName(want.hw)} ${ctxLabel(want.ctx).toLowerCase()}`))]);
      if (p.hw.length) groups.push([`Phần cứng · verdict cho ${modelName(want.model)}`, p.hw.slice(0, 4).map((id) => {
        const h = d.hardware.find((x) => x.id === id)!;
        return row(el("span", { className: "p-ico" }, icon("microchip")), shortHw(h), hwMeta(h), verdictOf(want.model, id), () => go(target, { hw: id }), false, "",
          `${modelName(want.model)} ${shortHw(h)} ${ctxLabel(want.ctx).toLowerCase()}`);
      })]);
      const views = PAGES.filter(([pg]) => pg !== "index.html");
      const vw = p.rest.length ? views.filter(([, t, l]) => p.rest.every((w) => `${t} ${l}`.toLowerCase().includes(w))) : views;
      const named = p.models.length || p.hw.length;
      const goto: Item[] = named
        ? [row(el("span", { className: "p-ico" }, icon("trending-up")), `Context tối đa của ${modelName(want.model)}`, "Đi tới view · giữ cấu hình", null,
            () => go("curve.html", { model: want.model, hw: want.hw, quant: want.quant })),
          row(el("span", { className: "p-ico" }, icon("columns-2")), "So sánh với cấu hình hiện tại", "Đi tới view · giữ cấu hình", null, () => {
            const q = stored(); const c = carry(q, "compare.html");
            const cur = c.get("c") ?? [base.model, base.hw, base.quant, base.ctx].join(",");
            close();
            nav.go(`compare.html?${new URLSearchParams([["c", cur], ["c", [want.model, want.hw, want.quant, want.ctx].join(",")], ["pin", "0"]])}`);
          })]
        : vw.map(([pg, t, l, ic]) => row(el("span", { className: "p-ico" }, icon(ic)), l, t, null, () => go(pg, {})));
      if (goto.length) groups.push(["Đi tới", goto]);
      items = groups.flatMap(([, its]) => its);
      active = Math.min(active, Math.max(0, items.length - 1));
      list.replaceChildren(...(items.length ? groups.flatMap(([g, its]) => [g ? el("div", { className: "pop-group field-label", textContent: g }) : null, ...its.map((i) => i.node)].filter(Boolean) as Node[])
        : [el("div", { className: "pop-empty" }, "Không tìm thấy gì. Thử: tên model (", el("code", { textContent: "qwen 35b" }), "), phần cứng (", el("code", { textContent: "4090" }),
          ", ", el("code", { textContent: "m4 max" }), "), context (", el("code", { textContent: "32k" }), "), quant (", el("code", { textContent: "q4" }), ") hoặc ", el("code", { textContent: "2x3090" }), ".")]));
      items.forEach((it, i) => { it.node.id = `pal-${i}`; it.node.classList.toggle("active", i === active); it.node.setAttribute("aria-selected", String(i === active)); });
      input.setAttribute("aria-activedescendant", items.length ? `pal-${active}` : "");
    };
    input.oninput = () => { active = 0; draw(); };
    box.addEventListener("keydown", (e) => {
      if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); }
      else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        e.preventDefault();
        active = (active + (e.key === "ArrowDown" ? 1 : -1) + items.length) % Math.max(1, items.length);
        draw(); items[active]?.node.scrollIntoView({ block: "nearest" });
      } else if (e.key === "Enter" && items[active]) { e.preventDefault(); items[active].go(); }
      else if (e.key === "Tab") { e.preventDefault(); const f = items[active]?.fill; if (f) { input.value = f; active = 0; draw(); } input.focus(); }
    });
    draw();
  }
  // Leaving a view: drop what it left on the shell (its config bar, inspector, unit callbacks, open popovers and sheets).
  const reset = () => {
    app.closeInspector(true);
    closePop();
    document.querySelector(".palette")?.remove();
    closeSheet();
    if (document.body.classList.contains("nav-sheet")) toggleNavSheet();
    spec = null;
    unitFns.length = 0;
    bar.replaceChildren();
    summary.replaceChildren();
  };
  setPage(page);
  shell = { app, setPage, reset };
  return app;
}

export type { PickItem };
