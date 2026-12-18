<!-- View 3 "Theo từng layer": one bar per layer (KV or recurrent state), a kind strip, experts grid. Numbers: buildLayers (layers.ts) in the worker.
     On several GPUs, each GPU's layers are marked on the chart and listed with the cache they keep (llama.cpp's default layer split). -->
<script lang="ts">
  import { app, KVS } from "#lib/app.svelte.ts";
  import { ask, latest } from "#lib/ask.ts";
  import Icon from "#lib/Icon.svelte";
  import Badge from "#lib/Badge.svelte";
  import ViewHead from "#lib/ViewHead.svelte";
  import CopyLink from "#lib/CopyLink.svelte";
  import Alert from "#lib/Alert.svelte";
  import ModelWarning from "#lib/ModelWarning.svelte";
  import StatCard from "#lib/StatCard.svelte";
  import { ctxLabel, gpuCount, num1, t } from "#lib/core.ts";
  import { layers as L } from "#lib/vm.ts";

  type Layer = L.Layer;
  const d = app.data!;
  app.kvIn(KVS, "f16");
  app.bar = {
    fields: ["model", "hw", "quant", "ctx", "kv"], kvs: KVS, verdicts: true, gpus: true,
    advanced: [
      { label: t("Số sequence", "Sequences"), min: 1, get: () => String(app.cfg.seq), set: (v) => { if (Number(v) >= 1) app.cfg.seq = Math.floor(Number(v)); } },
      { label: "-ub (n_ubatch)", min: 1, get: () => String(app.cfg.ub), set: (v) => { if (Number(v) >= 1) app.cfg.ub = Math.floor(Number(v)); } },
      { label: "--swa-full", checkbox: true, get: () => (app.cfg.swa ? "1" : "0"), set: (v) => { app.cfg.swa = v === "1"; } },
      { label: "--no-kv-unified", checkbox: true, get: () => (app.cfg.nku ? "1" : "0"), set: (v) => { app.cfg.nku = v === "1"; } },
    ],
    advancedNote: t("-ub quyết định cache của layer sliding.", "-ub sets the cache of sliding layers."),
  };

  let result = $state.raw<L.LayersResult | null>(null), error = $state<string | null>(null);
  const take = latest();
  $effect(() => {
    take(ask<{ layers: L.LayersResult }>({ layers: L.layersInput(d, { ...app.cfg }, gpuCount(d, app.cfg)) }),
      (x) => { result = x.layers; error = null; if (typeof sel === "number" && sel >= x.layers.layers.length) sel = null; },
      (e) => { result = null; error = e.message; });
  });

  const COLOR: Record<Layer["kind"], string> = { full: "kv", sliding: "sliding", linear: "recurrent", ffn: "overhead" };
  const mem = (l: Layer) => (l.kind === "linear" ? l.recurrent : l.kv);
  const MB = $derived(`M${app.unit === "GB" ? "B" : "iB"}`);
  const kindCount = (r: L.LayersResult) => {
    const n = new Map<string, number>();
    for (const l of r.layers) n.set(l.kind, (n.get(l.kind) ?? 0) + 1);
    return [...n].map(([k, c]) => `${c} ${k}`).join(" · ");
  };
  const ex = $derived(L.experts(d, app.cfg));
  const gpuOf = (r: L.LayersResult, i: number) => r.gpus?.find((g) => g.layers.includes(i))?.gpu;

  // The Inspector: a layer (its index is kept in the URL as `sel`), a total, or the experts.
  type Sel = number | "weights" | "kv" | "recurrent" | "experts";
  const s0 = app.get("sel");
  let sel = $state<Sel | null>(s0 && /^\d+$/.test(s0) ? Number(s0) : null);
  const onClose = () => { sel = null; };
  $effect(() => { app.set("sel", typeof sel === "number" ? String(sel) : null); });
  $effect(() => {
    const r = result, u = app.unit, s = sel;
    if (s == null || !r) return;
    if (s === "experts") { if (ex) app.inspect({ title: ex.detail.title, details: [ex.detail], onClose }); return; }
    if (typeof s !== "number") { const td = L.totalDetails(d, app.cfg, r, u)[s]; app.inspect({ title: td.title, details: [td], onClose }); return; }
    const l = r.layers[s], v = mem(l), mb = `M${u === "GB" ? "B" : "iB"}`;
    app.inspect({ title: `Layer ${s}`, details: L.layerDetails(d, app.cfg, r, s, u), onClose,
      head: v ? { label: `${L.KIND_LABEL()[l.kind]} · ${ctxLabel(l.tokens)} ${t("token", "tokens")}${r.gpus ? ` · GPU ${gpuOf(r, s)}` : ""}`, value: Number(num1(v.typical * 1000, u)).toFixed(0), unit: mb, sub: `${t("dải", "range")} ${num1(v.low * 1000, u)} – ${num1(v.high * 1000, u)} ${mb}` } : undefined });
  });

  // Chart: one vertical bar per layer on a shared scale, lo–hi tick, kind strip below.
  const H = 268, Lp = 48, R = 8, T = 26, B = 40, strip = 8;
  let W = $state(0);
  const chart = $derived.by(() => {
    const r = result;
    if (!r || !W) return null;
    const n = r.layers.length, top = Math.max(...r.layers.map((l) => mem(l)?.high ?? 0)) || 1;
    const slot = (W - Lp - R) / n, bw = Math.max(1, slot * 0.7);
    const y = (b: number) => H - B - (b / top) * (H - T - B);
    const every = Math.max(1, Math.ceil(n / Math.floor((W - Lp - R) / 28)));
    return { n, top, slot, bw, y, labels: r.layers.filter((l) => l.index % every === 0).map((l) => l.index) };
  });
  function key(e: KeyboardEvent) {
    const lastI = (result?.layers.length ?? 1) - 1, cur = typeof sel === "number" ? sel : -1;
    const next = e.key === "ArrowRight" ? cur + 1 : e.key === "ArrowLeft" ? cur - 1 : e.key === "Home" ? 0 : e.key === "End" ? lastI : null;
    if (next == null) return;
    e.preventDefault();
    sel = Math.min(lastI, Math.max(0, next));
  }
</script>

<ViewHead page="layers.html"><CopyLink /></ViewHead>
{#if error}<Alert msg="{t('Không tính được cấu hình này', 'Cannot compute this setup')}: {error}" />
{:else if !result}<div class="skel" style="height:220px"></div><div class="skel" style="height:140px"></div>
{:else}
  {@const r = result}
  {@const u = app.unit}
  {@const full = r.layers.filter((l) => l.kind === "full").reduce((a, l) => a + l.kv.typical, 0)}
  {@const sliding = r.layers.filter((l) => l.kind === "sliding")}
  <ModelWarning model={app.cfg.model} />
  <p class="t-body c-secondary">{L.summary(r, u, false) + app.ctxNote} {#if L.isUnverified(d, app.cfg)}<Badge v="unverified" />{/if}</p>
  <div class="grid-4">
    <StatCard label="Layer" ic="layers" value={String(r.layers.length)} sub={kindCount(r)} onclick={() => (sel = "kv")} />
    <StatCard label={t("KV ở layer full", "KV in full layers")} ic="memory-stick" value={r.kv.typical > 0 ? `${Math.round((full / r.kv.typical) * 100)}%` : "—"} sub="{num1(full, u)} / {num1(r.kv.typical, u)} {u}" onclick={() => (sel = "kv")} />
    <StatCard label={t("KV mỗi layer sliding", "KV per sliding layer")} ic="scan-search" value={sliding.length ? `${num1(sliding[0].kv.typical * 1000, u)} ${MB}` : "—"}
      sub={sliding.length ? t(`cửa sổ ${ctxLabel(sliding[0].tokens)} token · không tăng theo context`, `${ctxLabel(sliding[0].tokens)}-token window · does not grow with context`) : t("model không có layer sliding", "the model has no sliding layers")} onclick={() => { if (sliding.length) sel = sliding[0].index; }} />
    <StatCard label={t("Trọng số", "Weights")} ic="box" value="{num1(r.weights.typical, u)} {u}" sub={t("tổng model · chưa có số theo từng layer", "whole model · no per-layer numbers yet")} onclick={() => (sel = "weights")} />
  </div>
  <section class="card pad" style="gap:16px">
    <div class="chart-head">
      <span class="legend">{#each [...new Set(r.layers.map((l) => l.kind))] as k (k)}<span class="row" style="gap:6px"><i class="sw sw-{COLOR[k]}" aria-hidden="true"></i>{L.KIND_LABEL()[k]}</span>{/each}</span>
      <span class="end"><span class="kbd">←</span> <span class="kbd">→</span> {t("chọn layer", "pick a layer")}</span>
    </div>
    <div class="chart" tabindex="0" role="slider" aria-label={t("Chọn layer", "Pick a layer")} aria-valuemin={0} aria-valuemax={r.layers.length - 1}
      aria-valuenow={typeof sel === "number" ? sel : undefined} aria-valuetext={typeof sel === "number" ? `Layer ${sel}, ${L.KIND_LABEL()[r.layers[sel].kind]}` : undefined}
      onkeydown={key} bind:clientWidth={W}>
      {#if chart}
        {@const k = chart}
        <svg viewBox="0 0 {W} {H}" height={H} role="img" aria-label="{k.n} layer{t('', k.n === 1 ? '' : 's')}">
          {#each [0, 1, 2, 3, 4] as tk (tk)}
            <line x1={Lp} x2={W - R} y1={k.y((k.top * tk) / 4)} y2={k.y((k.top * tk) / 4)} class="grid" />
            <text x={Lp - 6} y={k.y((k.top * tk) / 4) + 4} text-anchor="end">{Number(num1(((k.top * tk) / 4) * 1000, u)).toFixed(0)}</text>
          {/each}
          <text x={Lp - 6} y={T - 8} text-anchor="end">{MB}</text>
          {#each r.gpus ?? [] as g (g.gpu)}
            {@const x0 = Lp + g.layers[0] * k.slot}
            {@const w = g.layers.length * k.slot}
            {#if g.layers[0] > 0}<line x1={x0} x2={x0} y1={T - 18} y2={H - B + strip + 6} stroke="var(--border-strong)" stroke-dasharray="3 3" />{/if}
            <text x={x0 + w / 2} y={T - 10} text-anchor="middle" data-gpu={g.gpu}>{w >= 40 ? `GPU ${g.gpu}` : g.gpu}</text>
          {/each}
          {#each r.layers as l (l.index)}
            {@const x = Lp + l.index * k.slot + (k.slot - k.bw) / 2}
            {@const v = mem(l)}
            <!-- the chart itself takes ←/→ -->
            <!-- svelte-ignore a11y_click_events_have_key_events, a11y_interactive_supports_focus -->
            <g role="button" aria-label="Layer {l.index}, {L.KIND_LABEL()[l.kind]}{r.gpus ? `, GPU ${gpuOf(r, l.index)}` : ''}" onclick={() => (sel = l.index)}>
              <rect x={Lp + l.index * k.slot} y={T} width={k.slot} height={H - T - B + strip + 6} fill="transparent" />
              {#if v && v.typical > 0}
                <rect {x} y={k.y(v.typical)} width={k.bw} height={k.y(0) - k.y(v.typical)} rx={Math.min(2, k.bw / 3)} fill="var(--data-{COLOR[l.kind]})" />
                {#if k.bw >= 4}<line x1={x + k.bw / 2} x2={x + k.bw / 2} y1={k.y(v.high)} y2={k.y(v.low)} stroke="var(--text-tertiary)" stroke-width="1" />{/if}
              {/if}
              <rect {x} y={H - B + 6} width={k.bw} height={strip} rx="1" fill="var(--data-{COLOR[l.kind]})" fill-opacity="0.7" />
              {#if sel === l.index}<rect x={x - 2} y={T - 4} width={k.bw + 4} height={H - T - B + strip + 14} rx="3" fill="none" stroke="var(--accent)" stroke-width="2" />{/if}
            </g>
          {/each}
          {#each k.labels as i (i)}<text x={Lp + i * k.slot + k.slot / 2} y={H - 6} text-anchor="middle">{i}</text>{/each}
        </svg>
      {/if}
    </div>
    {#if r.gpus}
      <div class="t-small c-secondary" data-gpus>
        <p>{t(`Chia cho ${r.gpus.length} GPU như llama.cpp mặc định (-ngl 999, theo tỉ lệ bộ nhớ: chia đều); KV và trạng thái của một layer nằm trên GPU của layer đó.`,
          `Split over ${r.gpus.length} GPUs as llama.cpp does by default (-ngl 999, in proportion to memory: evenly); a layer's KV and state sit on that layer's GPU.`)}
          <a href={app.hrefFor("gpugrid.html")} style="color:var(--accent);text-decoration:none">{t("Trọng số từng GPU", "Weights per GPU")} →</a></p>
        <ul style="margin:4px 0 0;padding-left:18px">{#each L.gpuText(r, u) as s (s)}<li class="t-mono-s">{s}</li>{/each}</ul>
      </div>
    {/if}
    <p class="t-small c-tertiary"><Icon name="info" size={14} /> {L.NO_LAYER_WEIGHTS()}</p>
  </section>
  {#if ex}
    <button type="button" class="card pad" style="gap:12px" data-inspect="1" onclick={() => (sel = "experts")}>
      <div class="section-head"><Icon name="grid-3x3" /><span class="t-h3">{ex.detail.title}</span></div>
      <div style="display:flex;flex-wrap:wrap;gap:3px">
        {#each Array.from({ length: ex.total }, (_, i) => i) as i (i)}<i style="width:10px;height:10px;border-radius:2px;{i < (ex.perToken ?? 0) ? 'background:var(--data-weights)' : 'border:1px solid var(--border-strong)'}"></i>{/each}
      </div>
    </button>
  {/if}
{/if}
