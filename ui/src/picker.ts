// Grouped, collapsible dropdown for long lists (hardware by vendor, models by family). The native <select> stays in the DOM (hidden) as the
// value holder; a <details> list replaces it on screen. Lists without groups keep the plain select.
export interface Opt { id: string; label: string; group?: string }

const VENDOR: Record<string, string> = { nvidia: "NVIDIA", amd: "AMD", apple: "Apple Silicon", intel: "Intel" };
export const vendorGroup = (vendor = "") => VENDOR[vendor] ?? (vendor || "Khác");

// Display family of a Hugging Face model id. Known families first; otherwise the repo name up to its first size / variant token.
const FAMILIES: [RegExp, string][] = [
  [/^qwen3-coder/i, "Qwen3-Coder"], [/^qwen3\.(\d+)/i, "Qwen3.$1"], [/^qwen3(guard)?-/i, "Qwen3"], 
  [/^gemma-?4/i, "Gemma 4"], [/^deepseek-v4/i, "DeepSeek V4"], [/^olmo|^olmicro/i, "OLMo"], [/^granite/i, "Granite"],
  [/nemotron/i, "Nemotron"], [/^aion/i, "Aion"], [/^asta|^dr-tulu/i, "Ai2 research"],
];
export function familyOf(id: string): string {
  const name = id.split("/").pop() ?? id;
  for (const [re, label] of FAMILIES) { const m = name.match(re); if (m) return label.replace("$1", m[1] ?? ""); }
  return /^qwen\//i.test(id) ? "Qwen (khác)" : name.split("-")[0];
}

export function groupOpts<T>(items: T[], key: (t: T) => string): Map<string, T[]> {
  const m = new Map<string, T[]>();
  for (const it of items) m.set(key(it), [...(m.get(key(it)) ?? []), it]);
  return [...m].sort(([a], [b]) => a.localeCompare(b)).reduce((acc, [k, v]) => acc.set(k, v), new Map<string, T[]>());
}

function el<K extends keyof HTMLElementTagNameMap>(tag: K, props: Partial<HTMLElementTagNameMap[K]> = {}, ...kids: (Node | string)[]) {
  const e = Object.assign(document.createElement(tag), props);
  e.append(...kids);
  return e;
}

let closer = false;
export function fillSelect(s: HTMLSelectElement, opts: Opt[], value: string, onChange: (v: string) => void): void {
  s.replaceChildren(...opts.map((o) => el("option", { value: o.id, textContent: o.label, selected: o.id === value })));
  s.onchange = () => onChange(s.value);
  s.parentElement?.querySelector(":scope > .pick")?.remove();
  if (!opts.some((o) => o.group)) { s.hidden = false; return; }
  s.hidden = true;
  const label = (id: string) => opts.find((o) => o.id === id)?.label ?? id;
  const top = el("summary", { textContent: label(value) });
  const root = el("details", { className: "pick" }, top);
  const list = el("div", { className: "pick-list" });
  for (const [g, items] of groupOpts(opts, (o) => o.group ?? "Khác")) {
    const box = el("details", { className: "pick-group", open: items.some((o) => o.id === value) }, el("summary", {}, `${g} `, el("small", { textContent: `(${items.length})` })));
    for (const o of items) {
      const b = el("button", { type: "button", textContent: o.label, className: "pick-item" });
      if (o.id === value) b.setAttribute("aria-current", "true");
      b.onclick = () => { root.open = false; if (s.value !== o.id) { s.value = o.id; top.textContent = o.label; onChange(o.id); fillSelect(s, opts, o.id, onChange); } };
      box.append(b);
    }
    list.append(box);
  }
  root.append(list);
  // Open towards the side that has room (the right-hand control would run off the screen).
  root.addEventListener("toggle", () => { if (root.open) { list.classList.remove("right"); list.classList.toggle("right", list.getBoundingClientRect().right > innerWidth - 8); } });
  s.after(root);
  if (!closer) {
    closer = true;
    document.addEventListener("pointerdown", (e) => document.querySelectorAll<HTMLDetailsElement>("details.pick[open]").forEach((d) => { if (!d.contains(e.target as Node)) d.open = false; }));
    document.addEventListener("keydown", (e) => { if (e.key === "Escape") document.querySelectorAll<HTMLDetailsElement>("details.pick[open]").forEach((d) => { d.open = false; d.querySelector("summary")?.focus(); }); });
  }
}
