// One state for the whole app: data, the shared config, the memory unit. Every view reads and writes it; the URL mirrors it.
import { DEFAULTS, KV_BYTES, pickId, posInt, type Config, type HardwareRec, type KvDtype, type UiData, type Unit } from "./core.ts";

export const KVS = Object.keys(KV_BYTES);

class App {
  data = $state.raw<UiData | null>(null);
  error = $state<string | null>(null);
  unit = $state<Unit>("GB");
  cfg = $state<Config>({ model: DEFAULTS.model, hw: DEFAULTS.hw, quant: DEFAULTS.quant, kv: "f16", ctx: DEFAULTS.ctx, seq: 1 });

  query = $derived(`?${new URLSearchParams({ model: this.cfg.model, hw: this.cfg.hw, quant: this.cfg.quant, kv: this.cfg.kv, ctx: String(this.cfg.ctx), seq: String(this.cfg.seq), unit: this.unit })}`);

  async load() {
    try {
      const r = await fetch("/data.json");
      if (!r.ok) throw new Error(`không tải được data.json (${r.status})`);
      const d: UiData = await r.json();
      // shortcut: copy of the defaults in ui/src/kit.ts loadData (trending model, strongest card); share one function when migrating for real.
      if (d.trending?.length) DEFAULTS.model = d.trending[0];
      const bw = (h: HardwareRec) => [Number(h.fields.memory_bandwidth_gbs?.value ?? 0), Number(h.fields.memory_gb?.value ?? 0)];
      const top = d.hardware.reduce<HardwareRec | null>((a, h) => (!a || bw(h)[0] > bw(a)[0] || (bw(h)[0] === bw(a)[0] && bw(h)[1] > bw(a)[1]) ? h : a), null);
      if (top) DEFAULTS.hw = top.id;
      const q = new URLSearchParams(location.search);
      this.cfg = {
        model: pickId(q, "model", d.models.map((m) => m.id), DEFAULTS.model), hw: pickId(q, "hw", d.hardware.map((h) => h.id), DEFAULTS.hw),
        quant: pickId(q, "quant", d.quants.map((x) => x.id), DEFAULTS.quant), kv: pickId(q, "kv", KVS, "f16") as KvDtype,
        ctx: posInt(q, "ctx", DEFAULTS.ctx), seq: posInt(q, "seq", 1),
      };
      this.unit = q.get("unit") === "GiB" ? "GiB" : "GB";
      this.data = d;
    } catch (e) {
      this.error = (e as Error).message;
    }
  }

  // A model change keeps the context inside the model's maximum.
  setModel(id: string) {
    const max = this.data?.models.find((m) => m.id === id)?.fields.max_context?.value as number | undefined;
    this.cfg.model = id;
    if (max && this.cfg.ctx > max) this.cfg.ctx = max;
  }
}
export const app = new App();
