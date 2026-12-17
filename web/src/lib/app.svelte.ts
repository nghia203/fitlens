// One state for the whole app: data, the shared config, the unit, the shell's panels. Every view reads and writes it.
// Like the old site, the config is kept out of the address bar: it lives in sessionStorage (same key, same parameter names), and
// "Sao chép liên kết" builds the full URL. A link that arrives with a query is read once, then the query is dropped from the bar.
import { untrack, type Snippet } from "svelte";
import { carry, clampContext, DEFAULTS, isLocal, KV_BYTES, LOCAL_QUANT, localize, localModel, MAX_GPUS, mergeQuery, path, pickId, posInt, readHeaders, t, type Config, type Detail, type HardwareRec, type KvDtype, type LocalModel, type UiData, type Unit } from "./core.ts";

export const KVS = Object.keys(KV_BYTES);
const KEY = "fitlens:q";
const LOCAL_KEY = "fitlens:gguf"; // the model read from a GGUF file on this machine, kept for the tab's session
// Shared between views (nav.ts carry keeps the same list); every other key belongs to the view that wrote it and is dropped on a view change.
const SHARED = ["model", "hw", "quant", "kv", "ctx", "seq", "ub", "swa", "nku", "ngpu", "unit"];

export type FieldKey = "model" | "hw" | "quant" | "ctx" | "kv";
// checkbox: get() returns "1" / "0"
export interface Adv { label: string; get: () => string; set: (v: string) => void; min?: number; max?: number; step?: string; placeholder?: string; text?: boolean; checkbox?: boolean }
export interface BarSpec {
  fields: FieldKey[];
  models?: UiData["models"];
  quants?: { id: string; label: string; title?: string }[];
  kvs?: string[];
  kvFixed?: string; // the view reads KV as f16 (speed fits): why
  verdicts?: boolean; // verdict badges in the model / hardware lists
  gpus?: boolean; // a GPU count next to the hardware (identical GPUs, app.cfg.ngpu); verdicts then count it too
  extra?: Snippet; // controls of the view, after the shared ones
  advanced?: Adv[];
  advancedNote?: string;
}
export interface InspectHead { label: string; value: string; unit?: string; sub?: string; extra?: Snippet }
export interface Inspect { title: string; details: Detail[]; head?: InspectHead; onClose?: () => void }

export interface Cfg extends Config { ub: number; swa: boolean; nku: boolean; ngpu: number }

class App {
  data = $state.raw<UiData | null>(null);
  error = $state<string | null>(null);
  unit = $state<Unit>("GB");
  cfg = $state<Cfg>({ model: DEFAULTS.model, hw: DEFAULTS.hw, quant: DEFAULTS.quant, kv: "f16", ctx: DEFAULTS.ctx, seq: 1, ub: 512, swa: false, nku: false, ngpu: 1 });
  // Keys of the current view (users, gpus, sel…), as strings; a view reads them when it mounts and writes them back.
  extra = $state<Record<string, string | string[]>>({});
  given = new Set<string>(); // keys the last read query had: a view with its own default (vLLM's bf16 KV) uses it only when the key was absent
  bar = $state.raw<BarSpec | null>(null); // null: the view has no config bar (compare)
  insp = $state.raw<Inspect | null>(null);
  palette = $state(false);
  navSheet = $state(false);
  cfgSheet = $state(false);
  toastMsg = $state<string | null>(null);
  ctxNote = $state(""); // " (context giảm còn …)" after a model change pulled the context down to the model's maximum
  // A GGUF file from the user's machine: its model and "GGUF" quant join the data (views remount on a data change).
  local = $state.raw<LocalModel | null>(null);
  #base: UiData | null = null;
  #withLocal(lm: LocalModel | null) {
    const d = this.#base!;
    this.local = lm;
    this.data = lm ? { ...d, models: [lm.model, ...d.models], quants: [...d.quants, lm.quant] } : d;
  }
  // Reads the header of the picked file(s) (every shard of a split model), builds the model and switches the config to it.
  // prefer: the profile to borrow the KV shape from, when several have the file's size.
  async openGguf(files: File[], prefer?: string) {
    const gg = files.filter((f) => /\.gguf$/i.test(f.name));
    if (!gg.length) throw new Error(t("Hãy chọn file .gguf", "Pick a .gguf file"));
    const parts = await readHeaders(gg);
    const first = [...gg].sort((a, b) => a.name.localeCompare(b.name, "en", { numeric: true }))[0];
    const lm = localModel(first.name, parts, this.#base!.models, prefer);
    this.#withLocal(lm);
    try { sessionStorage.setItem(LOCAL_KEY, JSON.stringify(lm)); } catch { /* full storage: kept for this page only */ }
    this.cfg.model = lm.model.id;
    this.cfg.quant = LOCAL_QUANT;
    this.toast(t("Đã đọc header file GGUF", "GGUF header read"));
    return lm;
  }
  closeGguf() {
    const was = this.local?.model.id;
    this.#withLocal(null);
    sessionStorage.removeItem(LOCAL_KEY);
    if (this.cfg.model === was) this.cfg.model = DEFAULTS.model;
    if (this.cfg.quant === LOCAL_QUANT) this.cfg.quant = DEFAULTS.quant;
  }

  query = $derived.by(() => {
    const c = this.cfg;
    const p = new URLSearchParams({ model: c.model, hw: c.hw, quant: c.quant, kv: c.kv, ctx: String(c.ctx), seq: String(c.seq), ub: String(c.ub),
      swa: c.swa ? "1" : "0", nku: c.nku ? "1" : "0", unit: this.unit });
    if (c.ngpu > 1) p.set("ngpu", String(c.ngpu)); // one GPU: no key, so links stay as they were
    for (const [k, v] of Object.entries(this.extra)) for (const x of Array.isArray(v) ? v : [v]) p.append(k, x);
    return `?${p}`;
  });
  // A link to another view carries the config (opened in a new tab it still has it); compare packs it into `c`, the GPU grid into `gpus`.
  hrefFor(page: string, q = new URLSearchParams(this.query)) {
    const s = carry(q, page).toString();
    return path(page) + (s ? `?${s}` : "");
  }
  // A link that arrives with a query: its keys win, the options it does not name keep their last values (nav.ts mergeQuery).
  arrive(search: string) { if (this.data && search) this.read(mergeQuery(search, this.query)); }

  // Reads the config from a query: the URL's, else the saved one.
  read(search: string) {
    const d = this.data!;
    const q = new URLSearchParams(search);
    this.given = new Set(q.keys());
    const kv = pickId(q, "kv", KVS, "f16") as KvDtype;
    this.cfg = {
      model: pickId(q, "model", d.models.map((m) => m.id), DEFAULTS.model), hw: pickId(q, "hw", d.hardware.map((h) => h.id), DEFAULTS.hw),
      quant: pickId(q, "quant", d.quants.map((x) => x.id), DEFAULTS.quant), kv, ctx: posInt(q, "ctx", DEFAULTS.ctx), seq: posInt(q, "seq", 1),
      ub: posInt(q, "ub", 512), swa: q.get("swa") === "1", nku: q.get("nku") === "1", ngpu: Math.min(posInt(q, "ngpu", 1), MAX_GPUS),
    };
    this.unit = q.get("unit") === "GiB" ? "GiB" : "GB";
    const extra: Record<string, string | string[]> = {};
    for (const k of new Set(q.keys())) if (!SHARED.includes(k)) { const all = q.getAll(k); extra[k] = all.length > 1 ? all : all[0]; }
    this.extra = extra;
  }

  async load() {
    try {
      const r = await fetch("/data.json");
      if (!r.ok) throw new Error(t(`không tải được data.json (${r.status})`, `could not load data.json (${r.status})`));
      const d: UiData = localize(await r.json()); // English notes on /en/
      // The first visit opens on the top trending model, on the strongest hardware (highest bandwidth, then most memory).
      if (d.trending?.length) DEFAULTS.model = d.trending[0];
      const bw = (h: HardwareRec) => [Number(h.fields.memory_bandwidth_gbs?.value ?? 0), Number(h.fields.memory_gb?.value ?? 0)];
      const top = d.hardware.reduce<HardwareRec | null>((a, h) => (!a || bw(h)[0] > bw(a)[0] || (bw(h)[0] === bw(a)[0] && bw(h)[1] > bw(a)[1]) ? h : a), null);
      if (top) DEFAULTS.hw = top.id;
      this.#base = d;
      let lm: LocalModel | null = null;
      try { lm = JSON.parse(sessionStorage.getItem(LOCAL_KEY) ?? "null"); } catch { /* a broken entry: ignore it */ }
      this.#withLocal(lm?.model && lm.quant ? lm : null);
      this.read(location.search || sessionStorage.getItem(KEY) || "");
    } catch (e) {
      this.error = (e as Error).message;
    }
  }
  save() { if (this.data) sessionStorage.setItem(KEY, this.query); }
  // A view with its own list of KV types (vLLM) moves the shared one into it, as the old per-view pickId did.
  kvIn(list: string[], dflt: string) {
    if (!list.includes(this.cfg.kv) || !this.given.has("kv")) this.cfg.kv = dflt as KvDtype;
    this.given.add("kv"); // from now on the KV is the user's (the old views wrote it into the URL)
  }

  // Run on every config change (the shell's effect): pulls the context down to the model's maximum and says so once, like each old view did.
  #clamped = false;
  clamp() {
    void this.query;
    if (this.cfg.quant === LOCAL_QUANT && !isLocal(this.cfg.model)) this.cfg.quant = DEFAULTS.quant;
    const n = clampContext(this.data!, this.cfg);
    if (n) { this.ctxNote = n; this.#clamped = true; } else if (this.#clamped) this.#clamped = false; else this.ctxNote = "";
  }
  get(key: string): string | null { const v = this.extra[key]; return v == null ? null : Array.isArray(v) ? v[0] : v; }
  getAll(key: string): string[] { const v = this.extra[key]; return v == null ? [] : Array.isArray(v) ? v : [v]; }
  // A write, not a read: a view's effect that calls set must not run again when a view change replaces `extra`, or the leaving view
  // writes its keys into the next view's query (the grid's `gpus` used to follow the user everywhere).
  set(key: string, v: string | string[] | null) { const e = untrack(() => this.extra); if (v == null) delete e[key]; else e[key] = v; }

  // Views call this from an effect: reading the current panel must not make that effect depend on it.
  inspect(o: Inspect) {
    const prev = untrack(() => this.insp);
    this.insp = o;
    if (prev?.onClose && prev.onClose !== o.onClose) prev.onClose();
  }
  closeInspector(silent = false) {
    const f = this.insp?.onClose;
    this.insp = null;
    if (!silent) f?.();
  }
  toast(msg: string) {
    this.toastMsg = msg;
    setTimeout(() => { if (this.toastMsg === msg) this.toastMsg = null; }, 2000);
  }
  copyLink() {
    navigator.clipboard.writeText(location.origin + location.pathname + this.query).then(() => this.toast(t("Đã sao chép liên kết", "Link copied")), () => this.toast(t("Không sao chép được", "Could not copy")));
  }
  // Leaving a view: what it left on the shell goes.
  leaveView() {
    this.closeInspector(true);
    this.palette = false;
    this.navSheet = false;
    this.cfgSheet = false;
    this.bar = null;
    this.extra = {};
  }
}
export const app = new App();
