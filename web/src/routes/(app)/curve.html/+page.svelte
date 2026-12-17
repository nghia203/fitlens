<!-- View 2 "Context tối đa": crossings from buildCurve (worker), chart sampled with fitMemory on a log2 axis, cards at common contexts. -->
<script lang="ts">
  import { app, KVS } from "#lib/app.svelte.ts";
  import { ask, latest } from "#lib/ask.ts";
  import Icon from "#lib/Icon.svelte";
  import Badge from "#lib/Badge.svelte";
  import VerdictIcon from "#lib/VerdictIcon.svelte";
  import ViewHead from "#lib/ViewHead.svelte";
  import CopyLink from "#lib/CopyLink.svelte";
  import Alert from "#lib/Alert.svelte";
  import ModelWarning from "#lib/ModelWarning.svelte";
  import StatCard from "#lib/StatCard.svelte";
  import { buildView, ctxLabel, fitInput, fmt, gbNum, gpuCount, num1, quickFit, rangeGB, stackName, t, vcls, type Config, type CurveResult, type View } from "#lib/core.ts";
  import { gpugrid as G } from "#lib/vm.ts";

  type Part = "weights" | "kv" | "recurrent" | "overhead" | "free";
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
  };

  let last = $state.raw<{ c: CurveResult; v: View; modelMax: number } | null>(null), error = $state<string | null>(null);
  const take = latest();
  $effect(() => {
    const cfg = { ...app.cfg }, unit = app.unit;
    const modelMax = d.models.find((x) => x.id === cfg.model)!.fields.max_context?.value as number | undefined;
    if (!modelMax) { last = null; error = t("hồ sơ model chưa có max_context", "the model profile has no max_context yet"); return; }
    take(ask<{ curve: CurveResult }>({ curve: { input: fitInput(d, cfg), modelMax, n: gpuCount(d, cfg) } }),
      ({ curve }) => { last = { c: curve, v: buildView(d, cfg, curve.at, unit), modelMax }; error = null; },
      (e) => { last = null; error = e.message; });
  });
  const h = $derived(d.hardware.find((x) => x.id === app.cfg.hw)!);
  const hwLabel = $derived(stackName(d, app.cfg, h));
  // On n identical GPUs: verdicts check the sum and each GPU (fitGpus); the chart plots sums, the same on any count.
  const fitN = (x: Config) => { try { return G.fitGpus(d, x).fit; } catch { return null; } };
  const cells = $derived.by(() => { try { return G.fitGpus(d, app.cfg).cells; } catch { return null; } });
  const ctxText = (n: number | null) => (n == null ? "—" : ctxLabel(n));
  const headline = $derived.by(() => {
    if (!last) return "";
    const { max } = last.c;
    if (max.low == null) return t("Không vừa, kể cả 1 token context", "Does not fit, not even with 1 token of context");
    if (max.capped) return t(`Vừa cả ${ctxLabel(last.modelMax)} context của model`, `Fits the model's full ${ctxLabel(last.modelMax)} context`);
    if (max.high == null) return t(`Chỉ vừa nếu lạc quan: tối đa ${ctxLabel(max.low)}`, `Fits only if optimistic: at most ${ctxLabel(max.low)}`);
    return t(`Chắc chắn vừa tới ${ctxLabel(max.high)} · điển hình ${ctxLabel(max.typical!)}`, `Surely fits up to ${ctxLabel(max.high)} · typical ${ctxLabel(max.typical!)}`);
  });
  const per1k = $derived.by(() => {
    const a = quickFit(d, { ...app.cfg, ctx: 1024 }), b = quickFit(d, { ...app.cfg, ctx: 2048 });
    return a && b ? b.kv.typical - a.kv.typical : null;
  });
  const steps = $derived(last ? [4096, 8192, 32768, 131072, 262144, 1048576].filter((n) => n <= last!.modelMax).slice(-5) : []); // 5 cards: 1M models drop 4K

  // Chart: stacked areas sampled with fitMemory (weights flat, KV growing), the error band, the capacity line, crossings, the current context.
  const H = 360, Lp = 56, R = 16, T = 24, B = 32, x0 = 10;
  let W = $state(0);
  const pts = $derived.by(() => {
    if (!last) return [];
    const x1 = Math.max(12, Math.ceil(Math.log2(last.modelMax)));
    const out: { ctx: number; w: number; r: number; kv: number; lo: number; hi: number }[] = [];
    for (let k = 0; k <= 96; k++) {
      const ctx = Math.round(2 ** (x0 + ((x1 - x0) * k) / 96));
      const f = quickFit(d, { ...app.cfg, ctx });
      if (f) out.push({ ctx, w: f.weights.typical, r: f.recurrent?.typical ?? 0, kv: f.kv.typical, lo: f.used.low, hi: f.used.high });
    }
    return out;
  });
  const chart = $derived.by(() => {
    if (!last || !pts.length || !W) return null;
    const unit = app.unit, cap = last.c.at.capacityBytes, x1 = Math.max(12, Math.ceil(Math.log2(last.modelMax)));
    const g = unit === "GB" ? 1e9 : 2 ** 30;
    const top = Math.max(cap, ...pts.map((p) => Math.min(p.hi, cap * 1.6)));
    const step = [4, 8, 16, 32, 64, 128].find((s) => top / g / s <= 6) ?? 256;
    const yMax = Math.ceil(((top / g) * 1.05) / step) * step * g;
    const x = (n: number) => Lp + ((Math.log2(n) - x0) / (x1 - x0)) * (W - Lp - R);
    const y = (b: number) => H - B - (Math.min(b, yMax) / yMax) * (H - T - B);
    const area = (hi: (p: (typeof pts)[0]) => number, lo: (p: (typeof pts)[0]) => number) =>
      pts.map((p) => `${x(p.ctx).toFixed(1)},${y(hi(p)).toFixed(1)}`).concat([...pts].reverse().map((p) => `${x(p.ctx).toFixed(1)},${y(lo(p)).toFixed(1)}`)).join(" ");
    const yTicks: number[] = [];
    for (let v = 0; v <= yMax / g + 1e-9; v += step) yTicks.push(v);
    const xTicks: number[] = [];
    for (let e = x0; e <= x1; e++) if ((e - x0) % (W < 600 ? 2 : 1) === 0) xTicks.push(e);
    const { max } = last.c;
    const cross = max.capped ? [] : ([[max.high, "fits", t("chắc chắn", "surely"), 0], [max.typical, "tight", t("điển hình", "typical"), 16]] as const).filter(([n]) => n != null && n >= 2 ** x0 && n <= 2 ** x1) as [number, string, string, number][];
    const cur = quickFit(d, app.cfg);
    const dot = cur && app.cfg.ctx >= 2 ** x0 && app.cfg.ctx <= 2 ** x1 ? { cx: x(app.cfg.ctx), cy: y(cur.used.typical), t: cur.used.typical } : null;
    const w0 = pts[0].w;
    return { g, cap, x, y, yTicks, xTicks, cross, dot, area, hasRec: pts.some((p) => p.r > 0), w0, w0Label: y(0) - y(w0) > 30 && W - Lp - R > 360 };
  });

  let selected = $state<Part | null>(null);
  const onClose = () => { selected = null; };
  $effect(() => {
    if (!selected || !last) return;
    const det = last.v.details[selected], r = last.c.at, unit = app.unit, p = selected;
    const range = p === "weights" ? r.weights : p === "kv" ? r.kv : p === "recurrent" ? r.recurrent : r.free;
    app.inspect({ title: det.title, details: [det], onClose,
      head: range ? { label: `${det.title} @ ${ctxLabel(app.cfg.ctx)}`, value: num1(range.typical, unit), unit, sub: `${t("dải", "range")} ${rangeGB(range, unit)}` } : undefined });
  });
  const keyShow = (p: Part) => (e: KeyboardEvent) => { if (e.key === "Enter") selected = p; };
</script>

<ViewHead page="curve.html"><CopyLink /></ViewHead>
{#if error}<Alert msg="{t('Không tính được cấu hình này', 'Cannot compute this setup')}: {error}" />
{:else if !last}<div class="skel" style="height:220px"></div><div class="skel" style="height:140px"></div>
{:else}
  {@const { c, v, modelMax } = last}
  {@const max = c.max}
  {@const unit = app.unit}
  {@const sure = max.capped ? modelMax : max.high}
  <ModelWarning model={app.cfg.model} />
  <div class="grid-4">
    <StatCard label={t("Chắc chắn vừa", "Surely fits")} value={sure == null ? t("Không", "None") : ctxText(sure)} sub={max.capped ? t("cả context tối đa của model", "the model's full max context") : t("cận trên dải sai số vẫn vừa", "fits even at the top of the error range")} dot="fits" color="fits" onclick={() => (selected = "free")} />
    <StatCard label={t("Điển hình", "Typical")} value={ctxText(max.capped ? modelMax : max.typical)} sub={t("giá trị điển hình chạm dung lượng", "where the typical value meets capacity")} dot="tight" color="tight" onclick={() => (selected = "free")} />
    <StatCard label={t("Lạc quan", "Optimistic")} value={ctxText(max.capped ? modelMax : max.low)} sub={t("cận dưới dải sai số", "bottom of the error range")} dot="nofit" onclick={() => (selected = "free")} />
    <StatCard label={t("KV mỗi 1K token", "KV per 1K tokens")} ic="memory-stick" value={per1k == null ? "—" : `${(gbNum(per1k, unit) * 1000).toFixed(0)} M${unit === "GB" ? "B" : "iB"}`} sub="{app.cfg.kv} · {t('tăng tuyến tính', 'grows linearly')}" onclick={() => (selected = "kv")} />
  </div>
  <section class="card pad" style="gap:16px">
    <div class="verdict-row"><VerdictIcon v={v.verdict} />
      <div class="grow"><div class="verdict-title {vcls(v.verdict)}" style="font-size:18px">{headline}{#if v.unverified}<Badge v="unverified" />{/if}</div>
        <p class="verdict-text">{t(`Ở ${ctxLabel(app.cfg.ctx)} cần ${fmt(c.at.used.typical, unit)} (dải ${rangeGB(c.at.used, unit)}) trên ${fmt(c.at.capacityBytes, unit)} của ${hwLabel}.`, `At ${ctxLabel(app.cfg.ctx)} it needs ${fmt(c.at.used.typical, unit)} (range ${rangeGB(c.at.used, unit)}) of ${fmt(c.at.capacityBytes, unit)} on ${hwLabel}.`)}{app.ctxNote}</p>
        {#if cells?.some((x) => !x.weights)}<p class="t-small c-tertiary" style="margin-top:6px">{t(`Hồ sơ model chưa có trọng số theo layer (params_per_layer…), nên trên ${cells.length} GPU chỉ kiểm được tổng VRAM và KV của từng GPU.`, `The model profile has no per-layer weights (params_per_layer…), so on ${cells.length} GPUs only the total VRAM and each GPU's KV are checked.`)}</p>
        {:else if cells && !max.capped}<p class="t-small c-tertiary" style="margin-top:6px">{t(`Trên ${cells.length} GPU, llama.cpp chia layer theo bộ nhớ và dừng khi một GPU đầy (GPU đầu giữ nhiều layer hơn), nên context tối đa là của GPU đầy nhất: sớm hơn chỗ đường tổng chạm vạch dung lượng.`, `On ${cells.length} GPUs llama.cpp splits the layers by memory and stops when one GPU is full (the first GPUs hold more layers), so the max context is the fullest GPU's: before the sum meets the capacity line.`)}</p>{/if}</div>
    </div>
    <div class="chart-head">
      <span class="legend">
        {#each [["weights", t("Trọng số", "Weights")], ["kv", "KV cache"], ...(pts.some((p) => p.r > 0) ? [["recurrent", t("Trạng thái hồi quy", "Recurrent state")]] : []), ["band", t("Dải sai số", "Error range")]] as [p, l] (p)}
          <button type="button" onclick={() => { if (p !== "band") selected = p as Part; }}><i class="sw sw-{p}" aria-hidden="true"></i>{l}</button>
        {/each}
      </span>
      <span class="end">{t("Trục ngang: context theo thang log₂ · bấm vùng để xem công thức", "Horizontal axis: context on a log₂ scale · click an area to see the formula")}</span>
    </div>
    <div class="chart" bind:clientWidth={W}>
      {#if chart}
        {@const k = chart}
        <svg viewBox="0 0 {W} {H}" height={H} role="img" aria-label={t(`Bộ nhớ theo context, dung lượng ${fmt(k.cap, unit)}`, `Memory by context, capacity ${fmt(k.cap, unit)}`)}>
          {#each k.yTicks as tk (tk)}<line x1={Lp} x2={W - R} y1={k.y(tk * k.g)} y2={k.y(tk * k.g)} class="grid" /><text x={Lp - 8} y={k.y(tk * k.g) + 4} text-anchor="end">{tk}</text>{/each}
          <text x={Lp - 8} y={T - 10} text-anchor="end">{unit}</text>
          {#each k.xTicks as e (e)}<text x={k.x(2 ** e)} y={H - B + 18} text-anchor="middle">{ctxLabel(2 ** e)}</text>{/each}
          <polygon points={k.area((p) => p.hi, (p) => p.lo)} fill="var(--data-band)" fill-opacity="0.14" pointer-events="none" />
          <polygon points={k.area((p) => p.w, () => 0)} fill="var(--data-weights)" fill-opacity="0.85" role="button" tabindex="0" aria-label={t("Trọng số", "Weights")} onclick={() => (selected = "weights")} onkeydown={keyShow("weights")}><title>{t("Trọng số", "Weights")}</title></polygon>
          {#if k.hasRec}<polygon points={k.area((p) => p.w + p.r, (p) => p.w)} fill="var(--data-recurrent)" fill-opacity="0.85" role="button" tabindex="0" aria-label={t("Trạng thái hồi quy", "Recurrent state")} onclick={() => (selected = "recurrent")} onkeydown={keyShow("recurrent")}><title>{t("Trạng thái hồi quy", "Recurrent state")}</title></polygon>{/if}
          <polygon points={k.area((p) => p.w + p.r + p.kv, (p) => p.w + p.r)} fill="var(--data-kv)" fill-opacity="0.85" role="button" tabindex="0" aria-label="KV cache" onclick={() => (selected = "kv")} onkeydown={keyShow("kv")}><title>KV cache</title></polygon>
          {#if k.w0Label}<text x={Lp + 16} y={k.y(k.w0 / 2) + 5} class="on-weights">{t("Trọng số", "Weights")} {num1(k.w0, unit)} {unit} — {t("không đổi theo context", "constant with context")}</text>{/if}
          <line x1={Lp} x2={W - R} y1={k.y(k.cap)} y2={k.y(k.cap)} stroke="var(--text-primary)" stroke-width="1.5" stroke-dasharray="6 4" role="button" tabindex="0" aria-label={t("Dung lượng", "Capacity")} onclick={() => (selected = "free")} onkeydown={keyShow("free")} />
          <text x={W - R} y={k.y(k.cap) - 8} text-anchor="end" class="lbl">{t("Dung lượng", "Capacity")} {num1(k.cap, unit)} {unit} · {hwLabel}</text>
          {#each k.cross as [n, color, label, dy] (label)}
            <line x1={k.x(n)} x2={k.x(n)} y1={T} y2={H - B} stroke="var(--status-{color})" stroke-dasharray="3 3" pointer-events="none" />
            <text x={k.x(n) + 6} y={T + 4 + dy} style="fill:var(--status-{color})">{label} ≤ {ctxLabel(n)}</text>
          {/each}
          {#if k.dot}
            <circle cx={k.dot.cx} cy={k.dot.cy} r="5" fill="var(--bg-canvas)" stroke="var(--text-primary)" stroke-width="2" />
            <text x={k.dot.cx + (k.dot.cx > W - 160 ? -10 : 10)} y={k.dot.cy - 10} text-anchor={k.dot.cx > W - 160 ? "end" : "start"} class="lbl">{ctxLabel(app.cfg.ctx)} · {num1(k.dot.t, unit)} {unit}</text>
          {/if}
        </svg>
      {/if}
    </div>
  </section>
  <div class="section-head"><Icon name="ruler" /><h2 class="t-h3">{t("Ở các mức context thường dùng", "At common context lengths")}</h2><span class="end">{t("Bấm để đặt context", "Click to set the context")}</span></div>
  <div class="grid-{Math.min(5, Math.max(3, steps.length))}">
    {#each steps as n (n)}
      {@const r = fitN({ ...app.cfg, ctx: n })}
      <button type="button" class="card stat" class:sel={n === app.cfg.ctx} title="{t('Đặt context', 'Set context to')} {ctxLabel(n)}" onclick={() => (app.cfg.ctx = n)}>
        <div class="row" style="justify-content:space-between"><span class="t-h3">{ctxLabel(n)}</span>{#if r}<Badge v={r.verdict} />{/if}</div>
        <div class="stat-sub mono">{r ? `${num1(r.used.typical, unit)} ${unit} · ${t("dải", "range")} ${num1(r.used.low, unit)}–${num1(r.used.high, unit)}` : "—"}</div>
      </button>
    {/each}
  </div>
{/if}
