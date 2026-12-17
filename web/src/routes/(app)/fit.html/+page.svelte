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
  import { buildView, ctxLabel, familyOf, fmt, gpuCount, hwMeta, isLocal, MAX_GPUS, modelMeta, modelName, num1, quantsFor, rangeGB, shortHw, t, vcls, type Config, type HardwareRec, type Verdict } from "#lib/core.ts";
  import { gpugrid as G, layers as L, run as R, runlog as RL } from "#lib/vm.ts";
  import RunCommand from "#lib/RunCommand.svelte";
  import LogCompare from "#lib/LogCompare.svelte";
  import type { RunLog } from "../../../../../ui/src/runlog.ts";

  type Part = "weights" | "kv" | "recurrent" | "overhead" | "free";
  const d = app.data!;
  const c = app.cfg;
  app.kvIn(KVS, "f16");
  app.bar = {
    fields: ["model", "hw", "quant", "ctx", "kv"], kvs: KVS, verdicts: true, gpus: true,
    advanced: [
      { label: t("Context (token)", "Context (tokens)"), min: 1, get: () => String(app.cfg.ctx), set: (v) => { if (Number(v) >= 1) app.cfg.ctx = Math.floor(Number(v)); } },
      { label: t("Số sequence", "Sequences"), min: 1, get: () => String(app.cfg.seq), set: (v) => { if (Number(v) >= 1) app.cfg.seq = Math.floor(Number(v)); } },
      { label: "-ub (n_ubatch)", min: 1, get: () => String(app.cfg.ub), set: (v) => { if (Number(v) >= 1) app.cfg.ub = Math.floor(Number(v)); } },
      { label: "--swa-full", checkbox: true, get: () => (app.cfg.swa ? "1" : "0"), set: (v) => { app.cfg.swa = v === "1"; } },
      { label: "--no-kv-unified", checkbox: true, get: () => (app.cfg.nku ? "1" : "0"), set: (v) => { app.cfg.nku = v === "1"; } },
    ],
    advancedNote: t("Số sequence: số chuỗi song song (llama.cpp -np). -ub quyết định cache của layer sliding.", "Sequences: parallel sequences (llama.cpp -np). -ub sets the cache of sliding layers."),
  };

  // On n identical GPUs (app.cfg.ngpu) the totals stay, the capacity grows and each GPU is checked too (fitGpus, gpugrid.ts).
  const out = $derived.by(() => {
    try { const g = G.fitGpus(d, app.cfg); return { g, r: g.fit, view: buildView(d, app.cfg, g.fit, app.unit), error: null }; }
    catch (e) { return { g: null, r: null, view: null, error: (e as Error).message }; }
  });
  // The count follows the hardware: unified memory is one device, and a count out of range is pulled back.
  $effect(() => { const k = gpuCount(d, app.cfg); if (app.cfg.ngpu !== k) app.cfg.ngpu = k; });
  const h = $derived(d.hardware.find((x) => x.id === app.cfg.hw)!);
  const label = (x: HardwareRec, cfg: Config = app.cfg) => { const k = gpuCount(d, { ...cfg, hw: x.id }); return (k > 1 ? `${k} × ` : "") + shortHw(x); };
  const hwLabel = $derived(label(h));
  const gridCfg = $derived<G.GridConfig>({ ...app.cfg, gpus: Array(out.g?.n ?? 1).fill(app.cfg.hw), ts: null, ngl: 999, ram: null });
  const k = $derived(out.view ? vcls(out.view.verdict) : "tight");
  const TITLE = { fits: t("Chạy vừa", "Fits"), tight: t("Hơi sát, chưa chắc", "Tight, not sure"), nofit: t("Không chạy vừa", "Does not fit") };
  const TAIL = {
    fits: t("Dù ước lượng lệch về phía xấu, vẫn còn dư chỗ.", "Even if the estimate is off on the bad side, there is room to spare."),
    tight: t("Con số sát dung lượng, nên có thể vừa, có thể không — tuỳ máy thật.", "The number is close to capacity, so it may or may not fit — it depends on the real machine."),
    nofit: t("Dù ước lượng lệch về phía tốt, vẫn thiếu chỗ.", "Even if the estimate is off on the good side, there is not enough room."),
  };
  // On a GPU stack whose total has room, the GPU that sets a worse verdict, to say why (llama.cpp's split gives the first GPUs a layer more).
  const blame = $derived.by(() => {
    const g = out.g, r = out.r;
    if (!g?.cells || !r || r.verdict === (r.used.high <= r.capacityBytes ? "fits" : r.used.low > r.capacityBytes ? "no_fit" : "tight")) return null;
    const x = g.cells.find((c) => c.verdict === r.verdict)!, u = app.unit, cap = `${num1(x.capacity ?? 0, u)} ${u}`, over = r.verdict === "no_fit";
    return t(`Tổng VRAM đủ, nhưng GPU ${x.device} giữ ${x.layers.length} layer${x.hasOutput ? " và layer output" : ""} nên ${over ? "tràn" : "sát"} ${cap} của nó.`,
      `The total is enough, but GPU ${x.device} holds ${x.layers.length} layers${x.hasOutput ? " and the output layer" : ""}, so it ${over ? "overflows" : "is close to"} its ${cap}.`);
  });
  const PARTS: [Part, string][] = [["weights", t("Trọng số", "Weights")], ["kv", "KV cache"], ["recurrent", t("Trạng thái hồi quy", "Recurrent state")], ["free", t("Còn trống", "Free")]];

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
  const lay = (n: number, kind: string) => t(`${n} layer ${kind}`, `${n} ${kind} layer${n === 1 ? "" : "s"}`);
  const layerMix = $derived(kvBy.map(([kind, x]) => lay(x.n, kind)).join(" + "));

  function card(p: Part) {
    const r = out.r!, u = app.unit;
    if (p === "weights") {
      const q = d.quants.find((x) => x.id === app.cfg.quant)!;
      return { value: fmt(r.weights.typical, u), rng: rangeGB(r.weights, u), note: `${Math.round((r.weights.typical / r.used.typical) * 100)}% · ${q.id} = ${+(q.entry.value as number).toFixed(2)} ${t("bit/trọng số", "bits/weight")}` };
    }
    if (p === "kv") return { value: fmt(r.kv.typical, u), rng: rangeGB(r.kv, u), note: layerMix };
    if (p === "recurrent") {
      if (r.recurrent && r.recurrent.typical > 0) return { value: fmt(r.recurrent.typical, u), rng: rangeGB(r.recurrent, u), note: t("Cố định, không tăng theo context", "Fixed, does not grow with context") };
      const linear = r.recurrent === null && /linear|mamba/.test(JSON.stringify(d.models.find((m) => m.id === app.cfg.model)!.fields.layer_types?.value ?? ""));
      return { value: "—", rng: t("không áp dụng", "not applicable"), note: linear ? t("Hồ sơ model chưa có kích thước trạng thái", "The model profile has no state sizes yet") : t("Model không có layer hồi quy", "The model has no recurrent layers") };
    }
    const free = r.capacityBytes - r.used.typical;
    return { value: free >= 0 ? fmt(free, u) : `−${fmt(-free, u)}`, rng: `${num1(r.capacityBytes - r.used.high, u)} – ${num1(r.capacityBytes - r.used.low, u)} ${u}`,
      note: r.capacityBytes - r.used.high < 0 ? (free < 0 ? t("Thiếu bộ nhớ ở giá trị điển hình", "Short of memory at the typical value") : t("Có thể âm ở cận trên dải sai số", "May go negative at the top of the error range")) : t("Còn dư cả ở cận trên dải sai số", "Room left even at the top of the error range") };
  }

  // "Để chắc chắn vừa": ways out when the verdict is tight or no fit. Each is a real engine run; clicking applies it.
  type S = { ic: string; title: string; sub: string; delta: string; v: Verdict; apply: () => void };
  const rank = (v: Verdict) => (v === "fits" ? 0 : v === "tight" ? 1 : 2);
  const suggestions = $derived.by((): S[] => {
    const r = out.r, u = app.unit, cfg: Config = { ...app.cfg };
    if (!r || r.verdict === "fits") return [];
    const s: S[] = [];
    const run = (x: Partial<Config>) => { try { return G.fitGpus(d, { ...cfg, ...x }).fit; } catch { return null; } };
    const hwFits = d.hardware.map((x) => ({ x, f: run({ hw: x.id }) })).filter((o) => o.f?.verdict === "fits")
      .sort((a, b) => Number(a.x.vendor !== h.vendor) - Number(b.x.vendor !== h.vendor) || a.f!.capacityBytes - b.f!.capacityBytes);
    if (hwFits[0]) { const { x, f } = hwFits[0]; s.push({ ic: "microchip", title: `${t("Đổi sang", "Switch to")} ${label(x, cfg)} · ${gpuCount(d, { ...cfg, hw: x.id }) * (x.fields.memory_gb.value as number)} GB`, sub: `${hwMeta(x)} · ${t("cùng model, quant, context", "same model, quant, context")}`,
      delta: `${t("trống", "free")} ${num1(f!.free.typical, u)} ${u}`, v: f!.verdict, apply: () => { app.cfg.hw = x.id; } }); }
    // More of the same GPU: the fewest that fit, else the fewest that help (llama.cpp splits the layers across them).
    const n = gpuCount(d, cfg);
    if (gpuCount(d, { ...cfg, ngpu: 2 }) === 2) {
      const more = Array.from({ length: MAX_GPUS - n }, (_, i) => n + 1 + i).map((k) => ({ k, f: run({ ngpu: k }) })).filter((o) => o.f && rank(o.f.verdict) < rank(r.verdict));
      const best = more.find((o) => o.f!.verdict === "fits") ?? more[0];
      if (best) s.push({ ic: "plus", title: t(`Dùng ${best.k} × ${shortHw(h)}`, `Use ${best.k} × ${shortHw(h)}`), sub: t(`Thêm ${best.k - n} GPU cùng loại · llama.cpp chia layer cho các GPU`, `${best.k - n} more of the same GPU · llama.cpp splits the layers across them`),
        delta: `${t("trống", "free")} ${num1(best.f!.free.typical, u)} ${u}`, v: best.f!.verdict, apply: () => { app.cfg.ngpu = best.k; } });
    }
    const fam = familyOf(cfg.model), size = (id: string) => (d.models.find((m) => m.id === id)!.fields.params_total?.value as number) ?? 0;
    const small = d.models.filter((m) => m.id !== cfg.model && familyOf(m.id) === fam && size(m.id) < size(cfg.model))
      .map((m) => ({ m, f: run({ model: m.id }) })).filter((o) => o.f?.verdict === "fits").sort((a, b) => size(b.m.id) - size(a.m.id))[0];
    if (small) s.push({ ic: "box", title: `${t("Model nhỏ hơn", "Smaller model")}: ${modelName(small.m.id)}`, sub: `${modelMeta(small.m)} · ${t("cùng họ", "same family")} ${fam}`, delta: `${num1(small.f!.used.typical, u)} ${u}`,
      v: small.f!.verdict, apply: () => { app.cfg.model = small.m.id; } });
    if (/^(f16|bf16|f32)$/.test(cfg.kv) && KVS.includes("q8_0") && r.kv.typical > 0) {
      const f = run({ kv: "q8_0" });
      if (f) s.push({ ic: "memory-stick", title: t(`KV cache q8_0 thay vì ${cfg.kv}`, `KV cache q8_0 instead of ${cfg.kv}`), sub: t("Giảm khoảng một nửa KV, chất lượng gần như không đổi", "Cuts the KV about in half, with almost the same quality"),
        delta: `−${num1(r.used.typical - f.used.typical, u)} ${u}`, v: f.verdict, apply: () => { app.cfg.kv = "q8_0"; } });
    }
    const qs = [...quantsFor(d.quants, cfg.model)].sort((a, b) => (b.entry.value as number) - (a.entry.value as number));
    const lower = qs.slice(qs.findIndex((x) => x.id === cfg.quant) + 1).map((x) => ({ x, f: run({ quant: x.id }) })).find((o) => o.f && rank(o.f.verdict) < rank(r.verdict));
    if (lower) s.push({ ic: "ruler", title: t(`Quant ${lower.x.id} thay vì ${cfg.quant}`, `Quant ${lower.x.id} instead of ${cfg.quant}`), sub: `${lower.x.entry.value} ${t("bit/trọng số · trọng số còn", "bits/weight · weights down to")} ${num1(lower.f!.weights.typical, u)} ${u}`,
      delta: `−${num1(r.used.typical - lower.f!.used.typical, u)} ${u}`, v: lower.f!.verdict, apply: () => { app.cfg.quant = lower.x.id; } });
    for (let x = 2 ** Math.floor(Math.log2(cfg.ctx - 1)); x >= 4096; x /= 2) {
      const f = run({ ctx: x });
      if (f && rank(f.verdict) < rank(r.verdict)) {
        const n = x;
        s.push({ ic: "ruler", title: `${t("Giảm context xuống", "Cut the context to")} ${ctxLabel(n)}`, sub: layerMix ? t(`Chỉ ${layerMix.split(" + ")[0]} tăng theo context`, `Only the ${layerMix.split(" + ")[0]} grow with context`) : t("KV cache tăng theo context", "The KV cache grows with context"),
          delta: `−${num1(r.used.typical - f.used.typical, u)} ${u}`, v: f.verdict, apply: () => { app.cfg.ctx = n; } });
        break;
      }
    }
    return s.sort((a, b) => rank(a.v) - rank(b.v)).slice(0, 4);
  });

  // "So với máy thật": a pasted llama.cpp log against this estimate; a vLLM log belongs to the serve view.
  function analyzeLog(l: RunLog) {
    if (l.runtime === "vllm") return { rows: [], mismatch: [], other: t("Đây là log của vLLM: dán nó ở trang Phục vụ · vLLM, nơi FitLens mô hình hoá pool KV của vLLM.", "This is a vLLM log: paste it on the Serve · vLLM page, where FitLens models vLLM's KV pool.") };
    const cfg = app.cfg, qs = quantsFor(d.quants, cfg.model).map((q) => q.id);
    const m = d.models.find((x) => x.id === cfg.model)!;
    // Another model in the log: compare nothing until the right one is picked (the closest profile of the same shape, if any).
    if (RL.sameShape(l, m) === false) {
      const s = l.shape, cand = RL.shapeMatches(l, d.models.filter((x) => !isLocal(x.id)))[0];
      const what = `${s.name ?? s.arch ?? "?"} (${s.layers} ${t("layer", "layers")}, n_embd ${s.embd}${s.params ? `, ${+(s.params / 1e9).toFixed(2)}B` : ""})`;
      return { rows: [], mismatch: [t(`model trong log là ${what}, không phải ${modelName(m.id)}`, `the log's model is ${what}, not ${modelName(m.id)}`)],
        other: cand ? undefined : t("FitLens chưa có hồ sơ model cùng hình dạng; mở file GGUF đó bằng nút cạnh ô chọn model để so.", "FitLens has no model profile of that shape; open that GGUF file with the button next to the model picker to compare."),
        apply: cand ? () => { app.cfg.model = cand.id; } : undefined, applyLabel: cand ? `${t("Chọn", "Pick")} ${modelName(cand.id)}${RL.sameName(l, cand.id) ? "" : t(" (cùng kiến trúc)", " (same architecture)")}` : undefined };
    }
    const want = RL.logConfig(l, qs);
    return {
      rows: out.r ? RL.compareLlama(l, out.r) : [],
      mismatch: RL.mismatches(l, { ctx: cfg.ctx, seq: cfg.seq, kv: cfg.kv, ub: cfg.ub, nku: cfg.nku, quant: cfg.quant }, qs),
      apply: () => {
        if (want.seq) app.cfg.seq = want.seq;
        if (want.ctx) app.cfg.ctx = want.ctx;
        if (want.kv && KVS.includes(want.kv)) app.cfg.kv = want.kv as typeof app.cfg.kv;
        if (want.ub) app.cfg.ub = want.ub;
        if (want.nku != null) app.cfg.nku = want.nku;
        if (want.quant) app.cfg.quant = want.quant;
      },
    };
  }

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
      head: range ? { label: det.title, value: num1(range.typical, u), unit: u, sub: `${t("dải", "range")} ${num1(range.low, u)} – ${num1(range.high, u)} ${u}`,
        extra: selected === "kv" && kvBy.length > 1 ? kvMix : undefined } : undefined });
  });
</script>

{#snippet kvMix()}
  {@const tot = kvBy.reduce((a, [, x]) => a + x.bytes, 0)}
  <div style="display:flex;flex-direction:column;gap:10px;margin-top:10px">
    <div style="display:flex;height:8px;border-radius:4px;overflow:hidden">{#each kvBy as [kind, x] (kind)}<i style="width:{(x.bytes / tot) * 100}%;background:var(--data-{kind === 'full' ? 'kv' : 'sliding'})"></i>{/each}</div>
    {#each kvBy as [kind, x] (kind)}
      <div class="row" style="gap:8px;font-size:14px;color:var(--text-secondary)"><i class="sw sw-{kind === 'full' ? 'kv' : 'sliding'}" aria-hidden="true"></i>
        <span class="grow">{lay(x.n, kind)}</span><span class="t-mono" style="color:var(--text-primary)">{fmt(x.bytes, app.unit)}</span></div>
    {/each}
  </div>
{/snippet}

<ViewHead page="fit.html">
  <button type="button" class="btn" onclick={() => goto(app.hrefFor("compare.html"))}><Icon name="plus" />{t("Thêm vào so sánh", "Add to compare")}</button>
  <CopyLink />
</ViewHead>
{#if out.error || !out.r || !out.view}
  <Alert msg="{t('Không tính được cấu hình này', 'Cannot compute this setup')}: {out.error}" />
{:else}
  {@const r = out.r}
  {@const v = out.view}
  {@const frac = h.fields.gpu_memory_fraction_default?.value as number | undefined}
  <ModelWarning model={c.model} />
  <section class="card pad" aria-live="polite">
    <div class="verdict-row"><VerdictIcon v={v.verdict} large />
      <div class="grow">
        <div class="verdict-title {k}">{TITLE[k]}{#if v.unverified}<Badge v="unverified" />{/if}</div>
        <p class="verdict-text">{t("Cần", "Needs")} <b>{fmt(r.used.typical, app.unit)}</b> ({t("dải", "range")} {rangeGB(r.used, app.unit)}) {t("trên", "of")}
          <b>{frac ? `${fmt(r.capacityBytes, app.unit)} (${Math.round(frac * 100)}% ${t("của", "of")} ${h.fields.memory_gb.value} GB)` : fmt(r.capacityBytes, app.unit)}</b> {t("của", "on")} {hwLabel}. {blame ?? TAIL[k]}{app.ctxNote}</p>
      </div>
    </div>
    <FitBar segments={v.segments.filter((s) => s.part !== "free")} capacity={r.capacityBytes} band={r.used} unit={app.unit} style="margin-top:28px"
      capLabel="{t('Dung lượng', 'Capacity')} {num1(r.capacityBytes, app.unit)} {app.unit} · {hwLabel}" {selected} onpick={(p) => (selected = p as Part)} />
    <div class="legend" style="margin-top:12px">
      {#each PARTS as [p, l] (p)}<button type="button" data-inspect="1" onclick={() => (selected = p)}><i class="sw sw-{p}" aria-hidden="true"></i>{l}</button>{/each}
      <button type="button" class="end" data-inspect="1" onclick={() => (selected = "overhead")}><Icon name="info" size={14} />{t("Chưa tính overhead / activation", "Overhead / activation not counted")}</button>
    </div>
    {#if out.g?.cells}
      <!-- Each GPU of the stack: its layers and what it holds against its own memory; the tightest one sets the verdict above. -->
      <div class="legend gpu-split" style="margin-top:14px;padding-top:14px;border-top:1px solid var(--border-subtle)">
        {#each out.g.cells as x (x.device)}
          {@const xt = G.cellText(d, gridCfg, x, app.unit)}
          <span>{#if x.verdict === "open"}<Badge v="tight" text={t("Chưa kết luận", "No verdict yet")} />{:else}<Badge v={x.verdict === "no_capacity" ? "tight" : x.verdict} />{/if}
            GPU {x.device} · {xt.layers}<b style="white-space:nowrap">{x.weights ? `${num1(x.known.typical, app.unit)} / ${num1(x.capacity ?? 0, app.unit)} ${app.unit}` : `KV ${num1(x.kv.typical, app.unit)} ${app.unit}`}</b></span>
        {/each}
        <a class="end" href={app.hrefFor("gpugrid.html")} style="color:var(--accent);text-decoration:none">{t("Chia layer từng GPU", "Layers per GPU")} →</a>
      </div>
      {#if out.g.cells.some((x) => x.verdict === "open")}
        <p class="t-small c-tertiary" style="margin-top:8px">{t("Hồ sơ model chưa có trọng số theo layer (params_per_layer…), nên chưa kiểm được từng GPU: kết luận ở trên dựa trên tổng VRAM.", "The model profile has no per-layer weights (params_per_layer…), so each GPU cannot be checked: the verdict above is on the total VRAM.")}</p>
      {/if}
    {/if}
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
  {@const local = isLocal(c.model) && app.local ? app.local : null}
  {@const rc = { file: local ? local.summary.file : `${modelName(c.model)}-${c.quant}.gguf`, layers: d.models.find((m) => m.id === c.model)!.fields.num_hidden_layers.value as number, kv: c.kv, ctx: c.ctx, seq: c.seq, ub: c.ub, swa: c.swa, nku: c.nku }}
  {#if suggestions.length}
    <section style="display:flex;flex-direction:column;gap:12px">
      <div class="section-head"><Icon name="lightbulb" /><h2 class="t-h3">{t("Cách để chạy vừa", "Ways to make it fit")}</h2><span class="end">{t("Bấm một cách để thử ngay — cấu hình được giữ khi bạn sang trang khác", "Click one to try it now — the setup is kept when you move to another page")}</span></div>
      {#each suggestions as s (s.title)}
        <button type="button" class="card sugg" onclick={() => { s.apply(); selected = null; app.closeInspector(true); }}>
          <span class="picker-logo" style="width:40px;height:40px;border-radius:10px"><Icon name={s.ic} size={18} /></span>
          <span class="grow"><div class="t-body" style="font-weight:500">{s.title}</div><div class="t-small c-secondary">{s.sub}</div></span>
          <span class="t-mono c-secondary">{s.delta}</span><Badge v={s.v} /><Icon name="arrow-right" />
        </button>
      {/each}
    </section>
  {/if}
  <RunCommand tabs={[{ id: "llama", label: "llama.cpp", ...R.llamaServer(rc), sources: R.SOURCES.llama }, { id: "ollama", label: "Ollama", ...R.ollama({ ...rc, local: !!local, quant: c.quant }), sources: R.SOURCES.ollama }]} />
  <LogCompare expect="llama.cpp" analyze={analyzeLog} />
{/if}
