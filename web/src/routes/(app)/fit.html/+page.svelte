<!-- View 1 "Kiểm tra cấu hình": verdict, memory bar, the four parts, and ways to make it fit. Numbers: engine fitMemory → buildView (fitbar.ts). -->
<script lang="ts">
  import { goto } from "$app/navigation";
  import { app, KVS } from "#lib/app.svelte.ts";
  import FitBar from "#lib/FitBar.svelte";
  import Icon from "#lib/Icon.svelte";
  import Badge from "#lib/Badge.svelte";
  import VerdictIcon from "#lib/VerdictIcon.svelte";
  import ViewHead from "#lib/ViewHead.svelte";
  import CopyLink from "#lib/CopyLink.svelte";
  import Alert from "#lib/Alert.svelte";
  import ModelWarning from "#lib/ModelWarning.svelte";
  import { tw } from "#lib/tween.ts";
  import { buildView, ctxLabel, familyOf, fitInput, fmt, hwMeta, modelMeta, modelName, num1, quickFit, rangeGB, shortHw, vcls, type Config, type Verdict } from "#lib/core.ts";
  import { engine, layers as L } from "#lib/vm.ts";

  type Part = "weights" | "kv" | "recurrent" | "overhead" | "free";
  const d = app.data!;
  const c = app.cfg;
  app.kvIn(KVS, "f16");
  app.bar = {
    fields: ["model", "hw", "quant", "ctx", "kv"], kvs: KVS, verdicts: true,
    advanced: [
      { label: "Context (token)", min: 1, get: () => String(app.cfg.ctx), set: (v) => { if (Number(v) >= 1) app.cfg.ctx = Math.floor(Number(v)); } },
      { label: "Số sequence", min: 1, get: () => String(app.cfg.seq), set: (v) => { if (Number(v) >= 1) app.cfg.seq = Math.floor(Number(v)); } },
      { label: "-ub (n_ubatch)", min: 1, get: () => String(app.cfg.ub), set: (v) => { if (Number(v) >= 1) app.cfg.ub = Math.floor(Number(v)); } },
      { label: "--swa-full", checkbox: true, get: () => (app.cfg.swa ? "1" : "0"), set: (v) => { app.cfg.swa = v === "1"; } },
      { label: "--no-kv-unified", checkbox: true, get: () => (app.cfg.nku ? "1" : "0"), set: (v) => { app.cfg.nku = v === "1"; } },
    ],
    advancedNote: "Số sequence: số chuỗi song song (llama.cpp -np). -ub quyết định cache của layer sliding.",
  };

  const out = $derived.by(() => {
    try { const r = engine.fitMemory(fitInput(d, app.cfg)); return { r, view: buildView(d, app.cfg, r, app.unit), error: null }; }
    catch (e) { return { r: null, view: null, error: (e as Error).message }; }
  });
  const h = $derived(d.hardware.find((x) => x.id === app.cfg.hw)!);
  const k = $derived(out.view ? vcls(out.view.verdict) : "tight");
  const TITLE = { fits: "Chạy vừa", tight: "Hơi sát, chưa chắc", nofit: "Không chạy vừa" };
  const TAIL = {
    fits: "Dù ước lượng lệch về phía xấu, vẫn còn dư chỗ.",
    tight: "Con số sát dung lượng, nên có thể vừa, có thể không — tuỳ máy thật.",
    nofit: "Dù ước lượng lệch về phía tốt, vẫn thiếu chỗ.",
  };
  const PARTS: [Part, string][] = [["weights", "Trọng số"], ["kv", "KV cache"], ["recurrent", "Trạng thái hồi quy"], ["free", "Còn trống"]];

  // "10 layer full + 50 sliding": how the model's KV layers split, from the engine's per-layer memory.
  const kvBy = $derived.by(() => {
    const by = new Map<string, { n: number; bytes: number }>();
    try {
      for (const l of L.buildLayers(L.layersInput(d, app.cfg)).layers) if (l.kind === "full" || l.kind === "sliding") {
        const x = by.get(l.kind) ?? { n: 0, bytes: 0 }; x.n++; x.bytes += l.kv.typical; by.set(l.kind, x);
      }
    } catch { /* the fit card says what is wrong */ }
    return [...by];
  });
  const layerMix = $derived(kvBy.map(([kind, x]) => `${x.n} layer ${kind}`).join(" + "));

  function card(p: Part) {
    const r = out.r!, u = app.unit;
    if (p === "weights") {
      const q = d.quants.find((x) => x.id === app.cfg.quant)!;
      return { value: fmt(r.weights.typical, u), rng: rangeGB(r.weights, u), note: `${Math.round((r.weights.typical / r.used.typical) * 100)}% · ${q.id} = ${q.entry.value} bit/trọng số` };
    }
    if (p === "kv") return { value: fmt(r.kv.typical, u), rng: rangeGB(r.kv, u), note: layerMix };
    if (p === "recurrent") {
      if (r.recurrent && r.recurrent.typical > 0) return { value: fmt(r.recurrent.typical, u), rng: rangeGB(r.recurrent, u), note: "Cố định, không tăng theo context" };
      const linear = r.recurrent === null && /linear|mamba/.test(JSON.stringify(d.models.find((m) => m.id === app.cfg.model)!.fields.layer_types?.value ?? ""));
      return { value: "—", rng: "không áp dụng", note: linear ? "Hồ sơ model chưa có kích thước trạng thái" : "Model không có layer hồi quy" };
    }
    const free = r.capacityBytes - r.used.typical;
    return { value: free >= 0 ? fmt(free, u) : `−${fmt(-free, u)}`, rng: `${num1(r.capacityBytes - r.used.high, u)} – ${num1(r.capacityBytes - r.used.low, u)} ${u}`,
      note: r.capacityBytes - r.used.high < 0 ? (free < 0 ? "Thiếu bộ nhớ ở giá trị điển hình" : "Có thể âm ở cận trên dải sai số") : "Còn dư cả ở cận trên dải sai số" };
  }

  // "Để chắc chắn vừa": ways out when the verdict is tight or no fit. Each is a real engine run; clicking applies it.
  type S = { ic: string; title: string; sub: string; delta: string; v: Verdict; apply: () => void };
  const rank = (v: Verdict) => (v === "fits" ? 0 : v === "tight" ? 1 : 2);
  const suggestions = $derived.by((): S[] => {
    const r = out.r, u = app.unit, cfg: Config = { ...app.cfg };
    if (!r || r.verdict === "fits") return [];
    const s: S[] = [];
    const run = (x: Partial<Config>) => quickFit(d, { ...cfg, ...x });
    const hwFits = d.hardware.map((x) => ({ x, f: run({ hw: x.id }) })).filter((o) => o.f?.verdict === "fits")
      .sort((a, b) => Number(a.x.vendor !== h.vendor) - Number(b.x.vendor !== h.vendor) || a.f!.capacityBytes - b.f!.capacityBytes);
    if (hwFits[0]) { const { x, f } = hwFits[0]; s.push({ ic: "microchip", title: `Đổi sang ${shortHw(x)} · ${x.fields.memory_gb.value} GB`, sub: `${hwMeta(x)} · cùng model, quant, context`,
      delta: `trống ${num1(f!.free.typical, u)} ${u}`, v: f!.verdict, apply: () => { app.cfg.hw = x.id; } }); }
    const fam = familyOf(cfg.model), size = (id: string) => (d.models.find((m) => m.id === id)!.fields.params_total?.value as number) ?? 0;
    const small = d.models.filter((m) => m.id !== cfg.model && familyOf(m.id) === fam && size(m.id) < size(cfg.model))
      .map((m) => ({ m, f: run({ model: m.id }) })).filter((o) => o.f?.verdict === "fits").sort((a, b) => size(b.m.id) - size(a.m.id))[0];
    if (small) s.push({ ic: "box", title: `Model nhỏ hơn: ${modelName(small.m.id)}`, sub: `${modelMeta(small.m)} · cùng họ ${fam}`, delta: `${num1(small.f!.used.typical, u)} ${u}`,
      v: small.f!.verdict, apply: () => { app.cfg.model = small.m.id; } });
    if (/^(f16|bf16|f32)$/.test(cfg.kv) && KVS.includes("q8_0") && r.kv.typical > 0) {
      const f = run({ kv: "q8_0" });
      if (f) s.push({ ic: "memory-stick", title: `KV cache q8_0 thay vì ${cfg.kv}`, sub: "Giảm khoảng một nửa KV, chất lượng gần như không đổi",
        delta: `−${num1(r.used.typical - f.used.typical, u)} ${u}`, v: f.verdict, apply: () => { app.cfg.kv = "q8_0"; } });
    }
    const qs = [...d.quants].sort((a, b) => (b.entry.value as number) - (a.entry.value as number));
    const lower = qs.slice(qs.findIndex((x) => x.id === cfg.quant) + 1).map((x) => ({ x, f: run({ quant: x.id }) })).find((o) => o.f && rank(o.f.verdict) < rank(r.verdict));
    if (lower) s.push({ ic: "ruler", title: `Quant ${lower.x.id} thay vì ${cfg.quant}`, sub: `${lower.x.entry.value} bit/trọng số · trọng số còn ${num1(lower.f!.weights.typical, u)} ${u}`,
      delta: `−${num1(r.used.typical - lower.f!.used.typical, u)} ${u}`, v: lower.f!.verdict, apply: () => { app.cfg.quant = lower.x.id; } });
    for (let x = 2 ** Math.floor(Math.log2(cfg.ctx - 1)); x >= 4096; x /= 2) {
      const f = run({ ctx: x });
      if (f && rank(f.verdict) < rank(r.verdict)) {
        const n = x;
        s.push({ ic: "ruler", title: `Giảm context xuống ${ctxLabel(n)}`, sub: layerMix ? `Chỉ ${layerMix.split(" + ")[0]} tăng theo context` : "KV cache tăng theo context",
          delta: `−${num1(r.used.typical - f.used.typical, u)} ${u}`, v: f.verdict, apply: () => { app.cfg.ctx = n; } });
        break;
      }
    }
    return s.sort((a, b) => rank(a.v) - rank(b.v)).slice(0, 4);
  });

  // The Inspector follows the selected part and redraws with the config; closing it clears the selection.
  let selected = $state<Part | null>((app.get("part") as Part | null) || null);
  const onClose = () => { selected = null; };
  $effect(() => { app.set("part", selected); });
  $effect(() => {
    const v = out.view, r = out.r, u = app.unit;
    if (!selected || !v || !r) return;
    const det = v.details[selected];
    const range = selected === "weights" ? r.weights : selected === "kv" ? r.kv : selected === "recurrent" ? r.recurrent : selected === "free" ? r.free : null;
    app.inspect({ title: det.title, details: [det], onClose,
      head: range ? { label: det.title, value: num1(range.typical, u), unit: u, sub: `dải ${num1(range.low, u)} – ${num1(range.high, u)} ${u}`,
        extra: selected === "kv" && kvBy.length > 1 ? kvMix : undefined } : undefined });
  });
</script>

{#snippet kvMix()}
  {@const tot = kvBy.reduce((a, [, x]) => a + x.bytes, 0)}
  <div style="display:flex;flex-direction:column;gap:10px;margin-top:10px">
    <div style="display:flex;height:8px;border-radius:4px;overflow:hidden">{#each kvBy as [kind, x] (kind)}<i style="width:{(x.bytes / tot) * 100}%;background:var(--data-{kind === 'full' ? 'kv' : 'sliding'})"></i>{/each}</div>
    {#each kvBy as [kind, x] (kind)}
      <div class="row" style="gap:8px;font-size:14px;color:var(--text-secondary)"><i class="sw sw-{kind === 'full' ? 'kv' : 'sliding'}" aria-hidden="true"></i>
        <span class="grow">{x.n} layer {kind}</span><span class="t-mono" style="color:var(--text-primary)">{fmt(x.bytes, app.unit)}</span></div>
    {/each}
  </div>
{/snippet}

<ViewHead page="fit.html">
  <button type="button" class="btn" onclick={() => goto(app.hrefFor("compare.html"))}><Icon name="plus" />Thêm vào so sánh</button>
  <CopyLink />
</ViewHead>
{#if out.error || !out.r || !out.view}
  <Alert msg="Không tính được cấu hình này: {out.error}" />
{:else}
  {@const r = out.r}
  {@const v = out.view}
  {@const frac = h.fields.gpu_memory_fraction_default?.value as number | undefined}
  <ModelWarning model={c.model} />
  <section class="card pad" aria-live="polite">
    <div class="verdict-row"><VerdictIcon v={v.verdict} large />
      <div class="grow">
        <div class="verdict-title {k}">{TITLE[k]}{#if v.unverified}<Badge v="unverified" />{/if}</div>
        <p class="verdict-text">Cần <b>{fmt(r.used.typical, app.unit)}</b> (dải {rangeGB(r.used, app.unit)}) trên
          <b>{frac ? `${fmt(r.capacityBytes, app.unit)} (${Math.round(frac * 100)}% của ${h.fields.memory_gb.value} GB)` : fmt(r.capacityBytes, app.unit)}</b> của {shortHw(h)}. {TAIL[k]}{app.ctxNote}</p>
      </div>
    </div>
    <FitBar segments={v.segments.filter((s) => s.part !== "free")} capacity={r.capacityBytes} band={r.used} unit={app.unit} style="margin-top:28px"
      capLabel="Dung lượng {num1(r.capacityBytes, app.unit)} {app.unit} · {shortHw(h)}" {selected} onpick={(p) => (selected = p as Part)} />
    <div class="legend" style="margin-top:12px">
      {#each PARTS as [p, l] (p)}<button type="button" data-inspect="1" onclick={() => (selected = p)}><i class="sw sw-{p}" aria-hidden="true"></i>{l}</button>{/each}
      <button type="button" class="end" data-inspect="1" onclick={() => (selected = "overhead")}><Icon name="info" size={14} />Chưa tính overhead / activation</button>
    </div>
  </section>
  <div class="grid-4">
    {#each PARTS as [p, l] (p)}
      {@const x = card(p)}
      <button type="button" class="card part-card" class:sel={selected === p} data-inspect="1" aria-pressed={selected === p} onclick={() => (selected = p)}>
        <div class="head"><i class="sw sw-{p}" aria-hidden="true"></i>{l}<Icon name="chevron-right" /></div>
        <div class="num" use:tw={x.value}></div><div class="rng">{x.rng}</div><div class="note">{x.note}</div>
      </button>
    {/each}
  </div>
  {#if suggestions.length}
    <section style="display:flex;flex-direction:column;gap:12px">
      <div class="section-head"><Icon name="lightbulb" /><h2 class="t-h3">Cách để chạy vừa</h2><span class="end">Bấm một cách để thử ngay — cấu hình được giữ khi bạn sang trang khác</span></div>
      {#each suggestions as s (s.title)}
        <button type="button" class="card sugg" onclick={() => { s.apply(); selected = null; app.closeInspector(true); }}>
          <span class="picker-logo" style="width:40px;height:40px;border-radius:10px"><Icon name={s.ic} size={18} /></span>
          <span class="grow"><div class="t-body" style="font-weight:500">{s.title}</div><div class="t-small c-secondary">{s.sub}</div></span>
          <span class="t-mono c-secondary">{s.delta}</span><Badge v={s.v} /><Icon name="arrow-right" />
        </button>
      {/each}
    </section>
  {/if}
{/if}
