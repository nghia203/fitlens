<!-- View 7 "Tốc độ · roofline": decode tok/s over context (buildRoofline in the worker) and where each token's time goes; the "past memory"
     region is buildCurve's typical max context at the same config (KV f16, like the speed fits). -->
<script lang="ts">
  import { app } from "#lib/app.svelte.ts";
  import { ask, latest } from "#lib/ask.ts";
  import Icon from "#lib/Icon.svelte";
  import Badge from "#lib/Badge.svelte";
  import ViewHead from "#lib/ViewHead.svelte";
  import CopyLink from "#lib/CopyLink.svelte";
  import Alert from "#lib/Alert.svelte";
  import ModelWarning from "#lib/ModelWarning.svelte";
  import StatCard from "#lib/StatCard.svelte";
  import { ctxLabel, fitInput, shortHw, t, type CurveResult } from "#lib/core.ts";
  import { roofline as RF } from "#lib/vm.ts";

  const d = app.data!;
  app.bar = {
    fields: ["model", "hw", "quant", "ctx", "kv"], kvFixed: t("Số đo tốc độ chạy với KV f16 (mặc định llama-bench), nên view này đọc KV là f16", "Speed was measured with KV f16 (the llama-bench default), so this view reads KV as f16"), verdicts: true,
    advanced: [
      { label: "-ub (n_ubatch)", min: 1, get: () => String(app.cfg.ub), set: (v) => { if (Number(v) >= 1) app.cfg.ub = Math.floor(Number(v)); } },
      { label: "--swa-full", checkbox: true, get: () => (app.cfg.swa ? "1" : "0"), set: (v) => { app.cfg.swa = v === "1"; } },
      { label: "--no-kv-unified", checkbox: true, get: () => (app.cfg.nku ? "1" : "0"), set: (v) => { app.cfg.nku = v === "1"; } },
    ],
  };
  const cfg = $derived({ model: app.cfg.model, hw: app.cfg.hw, quant: app.cfg.quant, ctx: app.cfg.ctx, ub: app.cfg.ub, swa: app.cfg.swa, nku: app.cfg.nku, kv: RF.KV_DTYPE });

  let last = $state.raw<{ r: RF.Roofline; memMax: number | null } | null>(null), error = $state<string | null>(null);
  const take = latest();
  $effect(() => {
    const c = cfg, full = { ...c, seq: 1 };
    const modelMax = d.models.find((x) => x.id === c.model)!.fields.max_context?.value as number | undefined;
    take(Promise.all([
      ask<{ roofline: RF.Roofline }>({ roofline: RF.rooflineInput(d, c) }),
      modelMax ? ask<{ curve: CurveResult }>({ curve: { input: fitInput(d, full), modelMax } }).catch(() => null) : Promise.resolve(null),
    ]), ([{ roofline }, curve]) => { const m = curve?.curve.max; last = { r: roofline, memMax: m && !m.capped ? m.typical ?? 0 : null }; error = null; },
    (e) => { last = null; error = e.message; });
  });
  const h = $derived(d.hardware.find((x) => x.id === app.cfg.hw)!);
  const tps = (x: number) => x.toFixed(x < 10 ? 1 : 0);
  const ms = (s: number) => `${(s * 1000).toFixed(s * 1000 < 10 ? 2 : 1)} ms`;
  const PARTS: [RF.TimePart, string][] = [["weights", "weights"], ["kv", "kv"], ["overhead", "overhead"]];

  let sel = $state<RF.DetailKey | null>(null);
  const onClose = () => { sel = null; };
  $effect(() => {
    if (!sel || !last) return;
    const det = RF.rooflineDetails(d, cfg, last.r, app.unit)[sel];
    app.inspect({ title: det.title, details: [det], onClose });
  });

  // Token/s over context on a log2 axis: predicted line with its band, dashed ceiling, red region past the memory limit.
  const H = 320, Lp = 48, R = 16, T = 20, B = 32, x0 = 10;
  let W = $state(0);
  const chart = $derived.by(() => {
    if (!last || !W) return null;
    const { r, memMax } = last;
    const pts = r.points.filter((p) => p.ctx >= 1024);
    if (pts.length < 2) return null;
    const x1 = Math.log2(r.xMax);
    const top = Math.max(...pts.map((p) => Math.max(p.upper.high, p.predicted?.high ?? 0)));
    const step = [1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500].find((s) => top / s <= 6) ?? 1000;
    const yMax = Math.ceil((top * 1.05) / step) * step;
    const x = (n: number) => Lp + ((Math.log2(n) - x0) / (x1 - x0)) * (W - Lp - R);
    const y = (v: number) => H - B - (v / yMax) * (H - T - B);
    const line = (f: (p: (typeof pts)[0]) => number) => pts.map((p) => `${x(p.ctx).toFixed(1)},${y(f(p)).toFixed(1)}`).join(" ");
    const yTicks: number[] = [];
    for (let v = 0; v <= yMax; v += step) yTicks.push(v);
    const xTicks: number[] = [];
    for (let e = x0; e <= Math.floor(x1); e++) if ((e - x0) % (W < 600 ? 2 : 1) === 0) xTicks.push(e);
    const mx = memMax != null && memMax < r.xMax ? Math.max(Lp, x(Math.max(1024, memMax))) : null;
    const band = pts[0].predicted ? pts.map((p) => `${x(p.ctx).toFixed(1)},${y(p.predicted!.high).toFixed(1)}`).concat([...pts].reverse().map((p) => `${x(p.ctx).toFixed(1)},${y(p.predicted!.low).toFixed(1)}`)).join(" ") : null;
    const cur = r.predicted ?? r.upper;
    const dot = app.cfg.ctx >= 1024 && app.cfg.ctx <= r.xMax ? { cx: x(app.cfg.ctx), cy: y(cur.typical), t: cur.typical } : null;
    return { x, y, yTicks, xTicks, mx, memMax, ceil: line((p) => p.upper.typical), pred: band ? line((p) => p.predicted!.typical) : null, band, dot };
  });
  const keySel = (k: RF.DetailKey) => (e: KeyboardEvent) => { if (e.key === "Enter") sel = k; };
</script>

<ViewHead page="roofline.html"><CopyLink /></ViewHead>
{#if error}<Alert msg="{t('Không tính được cấu hình này', 'Cannot compute this setup')}: {error}" />
{:else if !last}<div class="skel" style="height:220px"></div><div class="skel" style="height:140px"></div>
{:else}
  {@const r = last.r}
  {@const total = r.split.weights.typical + r.split.kv.typical + r.split.overhead.typical}
  {@const cav = RF.caveats(d, cfg)}
  <ModelWarning model={cfg.model} />
  <div class="grid-3">
    <StatCard label="{t('Dự đoán', 'Predicted')} @ {ctxLabel(cfg.ctx)}" ic="activity" value={r.predicted ? `${tps(r.predicted.typical)} tok/s` : t("Chưa có", "Not known")}
      sub={r.predicted ? `${t("dải", "range")} ${tps(r.predicted.low)} – ${tps(r.predicted.high)} tok/s` : t("chưa có số đo cho phần cứng/quant này", "no measurements for this hardware/quant yet")} onclick={() => (sel = "predicted")} />
    <StatCard label={t("Trần băng thông", "Bandwidth ceiling")} ic="gauge" value="{tps(r.upper.typical)} tok/s" sub="{h.fields.memory_bandwidth_gbs?.value} GB/s ÷ {t('byte đọc mỗi token', 'bytes read per token')}" onclick={() => (sel = "upper")} />
    <StatCard label={t("Nút thắt", "Bottleneck")} ic="zap" value={RF.PART_LABEL()[r.bottleneck]} sub="{Math.round((r.split[r.bottleneck].typical / total) * 100)}% {t('thời gian mỗi token', 'of the time per token')}" onclick={() => (sel = r.bottleneck)} />
  </div>
  <section class="card pad" style="gap:16px">
    <div class="chart-head">
      <div class="grow"><div class="t-h3">{r.predicted ? `≈ ${RF.fmtTpsRange(r.predicted)}` : `${t("Tối đa", "At most")} ${RF.fmtTpsRange(r.upper)}`} {#if RF.unverified(d, cfg)}<Badge v="unverified" />{/if}</div>
        <div class="t-small c-secondary">Decode batch 1 {t("trên", "on")} {shortHw(h)} · KV {RF.KV_DTYPE}{app.ctxNote}</div></div>
      <span class="legend">
        <button type="button" onclick={() => (sel = "predicted")}><i class="sw sw-weights"></i>{t("Dự đoán", "Predicted")}</button>
        <button type="button" onclick={() => (sel = "upper")}><i class="sw sw-line"></i>{t("Trần băng thông", "Bandwidth ceiling")}</button>
        {#if last.memMax != null}<span class="row" style="gap:6px"><i class="sw" style="background:var(--status-nofit-subtle);border:1px solid var(--status-nofit-border)"></i>{t("Vượt bộ nhớ", "Out of memory")}</span>{/if}
      </span>
    </div>
    <div class="chart" bind:clientWidth={W}>
      {#if chart}
        {@const k = chart}
        <svg viewBox="0 0 {W} {H}" height={H} role="img" aria-label={t("Tốc độ decode theo context", "Decode speed by context")}>
          {#if k.mx != null}
            <rect x={k.mx} y={T} width={W - R - k.mx} height={H - T - B} fill="var(--status-nofit-subtle)" />
            <line x1={k.mx} x2={k.mx} y1={T} y2={H - B} stroke="var(--status-nofit-border)" />
            <text x={Math.min(k.mx + 8, W - R - 150)} y={T + 14} style="fill:var(--status-nofit)">{t("vượt bộ nhớ sau", "out of memory after")} ~{ctxLabel(k.memMax!)}</text>
          {/if}
          {#each k.yTicks as v (v)}<line x1={Lp} x2={W - R} y1={k.y(v)} y2={k.y(v)} class="grid" /><text x={Lp - 8} y={k.y(v) + 4} text-anchor="end">{v}</text>{/each}
          <text x={Lp - 8} y={T - 8} text-anchor="end">tok/s</text>
          {#each k.xTicks as e (e)}<text x={k.x(2 ** e)} y={H - B + 18} text-anchor="middle">{ctxLabel(2 ** e)}</text>{/each}
          <polyline points={k.ceil} fill="none" stroke="var(--text-primary)" stroke-width="1.5" stroke-dasharray="6 4" role="button" tabindex="0" aria-label={t("Trần băng thông", "Bandwidth ceiling")} onclick={() => (sel = "upper")} onkeydown={keySel("upper")} />
          {#if k.band && k.pred}
            <polygon points={k.band} fill="var(--data-weights)" fill-opacity="0.15" pointer-events="none" />
            <polyline points={k.pred} fill="none" stroke="var(--data-weights)" stroke-width="2.5" role="button" tabindex="0" aria-label={t("Tốc độ dự đoán", "Predicted speed")} onclick={() => (sel = "predicted")} onkeydown={keySel("predicted")} />
          {/if}
          {#if k.dot}
            <circle cx={k.dot.cx} cy={k.dot.cy} r="5" fill="var(--bg-canvas)" stroke="var(--text-primary)" stroke-width="2" />
            <text x={k.dot.cx + (k.dot.cx > W - 160 ? -10 : 10)} y={k.dot.cy - 10} text-anchor={k.dot.cx > W - 160 ? "end" : "start"} class="lbl">{ctxLabel(cfg.ctx)} · {tps(k.dot.t)} tok/s</text>
          {/if}
        </svg>
      {/if}
    </div>
  </section>
  <section class="card pad" style="gap:14px">
    <div class="section-head"><Icon name="activity" /><h2 class="t-h3">{t("Thời gian mỗi token", "Time per token")} @ {ctxLabel(cfg.ctx)}</h2><span class="end t-mono">{ms(total)} ≈ {tps(1 / total)} tok/s</span></div>
    <div style="display:flex;height:40px;border-radius:8px;overflow:hidden;gap:2px">
      {#each PARTS.filter(([p]) => r.split[p].typical > 0) as [p, sw] (p)}
        {@const w = (r.split[p].typical / total) * 100}
        <button type="button" class="fb-seg {sw}" style="position:relative;width:{w}%;height:100%" title="{RF.PART_LABEL()[p]}: {ms(r.split[p].typical)}" data-inspect="1" onclick={() => (sel = p)}>
          {#if w > 12}<span class="fb-seg-val">{ms(r.split[p].typical)}</span>{/if}</button>
      {/each}
    </div>
    <div class="legend">{#each PARTS as [p, sw] (p)}<button type="button" data-inspect="1" onclick={() => (sel = p)}><i class="sw sw-{sw}"></i>{RF.PART_LABEL()[p]}<b>{ms(r.split[p].typical)}</b></button>{/each}</div>
    <p class="t-mono-s c-tertiary">{r.predicted ? t("giây/token = a × (byte trọng số + byte KV) / băng thông + b_s", "seconds/token = a × (weight bytes + KV bytes) / bandwidth + b_s") : t("Chưa có hệ số fit: chỉ là thời gian đọc tối thiểu (a = 1, b_s = 0)", "No fit factors yet: this is only the minimum read time (a = 1, b_s = 0)")}</p>
  </section>
  {#if cav.length}<div class="alert info" role="note"><Icon name="info" /><ul style="margin:0;padding-left:18px">{#each cav as c (c)}<li>{c}</li>{/each}</ul></div>{/if}
{/if}
