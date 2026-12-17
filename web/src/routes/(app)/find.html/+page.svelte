<!-- View "Máy của tôi chạy được gì?" (reverse search): one hardware, one context → every model with the best quant that surely fits, the
     longest context and the speed. Numbers: buildFinder (finder.ts) in the worker; sorting, filtering and text happen here. -->
<script lang="ts">
  import { app, KVS } from "#lib/app.svelte.ts";
  import { askFinder, latest } from "#lib/ask.ts";
  import Icon from "#lib/Icon.svelte";
  import Badge from "#lib/Badge.svelte";
  import VerdictIcon from "#lib/VerdictIcon.svelte";
  import ViewHead from "#lib/ViewHead.svelte";
  import CopyLink from "#lib/CopyLink.svelte";
  import Alert from "#lib/Alert.svelte";
  import Segmented from "#lib/Segmented.svelte";
  import { buildView, ctxLabel, fmt, LOCAL_QUANT, modelName, num1, rangeGB, stackName, t, vcls, verdictLabel } from "#lib/core.ts";
  import { finder as F, roofline as RF } from "#lib/vm.ts";

  const d = app.data!;
  app.kvIn(KVS, "f16");
  // View keys: q = quant (auto or an id), sort, s = text filter, all = show what does not fit.
  let quant = $state(app.get("q") && (app.get("q") === F.AUTO || d.quants.some((x) => x.id === app.get("q"))) ? app.get("q")! : F.AUTO);
  let sort = $state<F.SortKey>((["size", "speed", "ctx"] as const).find((k) => k === app.get("sort")) ?? "size");
  let text = $state(app.get("s") ?? ""), all = $state(app.get("all") === "1"), more = $state(false);
  $effect(() => { app.set("q", quant === F.AUTO ? null : quant); app.set("sort", sort === "size" ? null : sort); app.set("s", text || null); app.set("all", all ? "1" : null); });

  const QUANTS = $derived([{ id: F.AUTO, label: t("Tự chọn", "Auto"), title: t(`Mức cao nhất chắc chắn vừa, tối đa ${F.AUTO_MAX}`, `The highest quant that surely fits, up to ${F.AUTO_MAX}`) },
    ...d.quants.filter((x) => x.id !== LOCAL_QUANT).sort((a, b) => (a.entry.value as number) - (b.entry.value as number)).map((x) => ({ id: x.id, label: x.id, title: `${x.entry.value} ${t("bit/trọng số", "bits/weight")}` }))]);
  app.bar = {
    fields: ["hw", "ctx", "kv"], kvs: KVS, gpus: true,
    advanced: [
      { label: t("Số sequence", "Sequences"), min: 1, get: () => String(app.cfg.seq), set: (v) => { if (Number(v) >= 1) app.cfg.seq = Math.floor(Number(v)); } },
      { label: "-ub (n_ubatch)", min: 1, get: () => String(app.cfg.ub), set: (v) => { if (Number(v) >= 1) app.cfg.ub = Math.floor(Number(v)); } },
    ],
  };

  let rows = $state.raw<F.FinderRow[] | null>(null), error = $state<string | null>(null), busy = $state(false);
  const take = latest();
  $effect(() => {
    const c = app.cfg, cfg: F.FinderConfig = { hw: c.hw, kv: c.kv, ctx: c.ctx, seq: c.seq, ub: c.ub, swa: c.swa, nku: c.nku, ngpu: c.ngpu, quant };
    busy = true;
    take(askFinder<{ finder: F.FinderRow[] }>(d, cfg), (x) => { rows = x.finder; error = null; busy = false; }, (e) => { error = e.message; busy = false; });
  });
  const h = $derived(d.hardware.find((x) => x.id === app.cfg.hw)!);
  const hwLabel = $derived(stackName(d, app.cfg, h));
  const n = $derived(rows ? F.counts(rows) : null);
  const shown = $derived(rows ? F.sortRows(rows, sort).filter((r) => (all || r.verdict !== "no_fit") && F.matches(r, text)) : []);
  const LIMIT = 40;
  const list = $derived(more ? shown : shown.slice(0, LIMIT));
  const cap = $derived(rows?.[0]?.fit.capacityBytes ?? 0);
  // The largest model that surely fits, by parameter count: the headline.
  const top = $derived(rows ? F.sortRows(rows, "size").find((r) => r.verdict === "fits") ?? null : null);

  const B = (x: number) => (x >= 1e12 ? `${+(x / 1e12).toFixed(1)}T` : x >= 10e9 ? `${Math.round(x / 1e9)}B` : `${+(x / 1e9).toFixed(1)}B`);
  const meta = (r: F.FinderRow) => [r.params ? B(r.params) : null, r.moe ? (r.active ? `MoE A${B(r.active)}` : "MoE") : "dense"].filter(Boolean).join(" · ");
  const tps = (r: F.FinderRow) => (r.speed ? `${r.speed.kind === "ceiling" ? "≤ " : "≈ "}${r.speed.value.typical >= 100 ? Math.round(r.speed.value.typical) : r.speed.value.typical.toFixed(1)}` : "—");
  const maxText = (r: F.FinderRow) => r.maxCtx.sure == null ? (r.maxCtx.typical == null ? "—" : `≈ ${ctxLabel(r.maxCtx.typical)}`)
    : r.maxCtx.sure >= r.maxCtx.modelMax ? `${ctxLabel(r.maxCtx.modelMax)} (max)` : ctxLabel(r.maxCtx.sure);
  const pct = (b: number, s: number) => `${Math.min(100, (b / s) * 100)}%`;
  const over = (r: F.FinderRow) => r.fit.used.low - r.fit.capacityBytes;

  // A row opens the Inspector with the memory receipt of that model at that quant; the shared config follows it so the
  // other views open on it.
  let sel = $state<string | null>(app.get("sel"));
  $effect(() => { app.set("sel", sel); });
  const onClose = () => { sel = null; };
  $effect(() => {
    const r = sel && rows?.find((x) => x.model === sel);
    if (!r) return;
    const cfg = { ...app.cfg, model: r.model, quant: r.quant, ctx: r.ctx };
    const v = buildView(d, cfg, r.fit, app.unit);
    app.inspect({ title: `${modelName(r.model)} · ${r.quant}`, onClose, details: [v.details.weights, v.details.kv, ...(r.fit.recurrent ? [v.details.recurrent] : []), v.details.free],
      head: { label: t(`Tổng cần ở ${ctxLabel(r.ctx)}`, `Total needed at ${ctxLabel(r.ctx)}`), value: num1(r.fit.used.typical, app.unit), unit: app.unit, sub: `${t("dải", "range")} ${rangeGB(r.fit.used, app.unit)} · ${t("dung lượng", "capacity")} ${fmt(r.fit.capacityBytes, app.unit)}`, extra: links } });
  });
  function open(r: F.FinderRow) {
    Object.assign(app.cfg, { model: r.model, quant: r.quant });
    sel = r.model;
  }
</script>

{#snippet links()}
  <div class="row" style="gap:8px;flex-wrap:wrap;margin-top:12px">
    <a class="btn s" href={app.hrefFor("fit.html")}><Icon name="gauge" />{t("Xem chi tiết", "Details")}</a>
    <a class="btn s" href={app.hrefFor("curve.html")}><Icon name="trending-up" />Context</a>
    <a class="btn s" href={app.hrefFor("roofline.html")}><Icon name="zap" />{t("Tốc độ", "Speed")}</a>
    <a class="btn s" href={app.hrefFor("gpugrid.html")}><Icon name="server" />{t("Lệnh chạy", "Run command")}</a>
  </div>
{/snippet}

<ViewHead page="find.html"><CopyLink /></ViewHead>
{#if error}<Alert msg="{t('Không tính được', 'Cannot compute')}: {error}" />
{:else if !rows || !n}<div class="skel" style="height:120px"></div><div class="skel" style="height:320px"></div>
{:else}
  <div class="banner {top ? 'fits' : 'nofit'}" style="align-items:flex-start">
    <VerdictIcon v={top ? "fits" : "no_fit"} />
    <div class="grow">
      <div class="t-body-l" style="font-weight:600">
        {#if top}{t(`${hwLabel} chạy vừa ${n.fits} model ở ${ctxLabel(app.cfg.ctx)} context`, `${hwLabel} fits ${n.fits} models at ${ctxLabel(app.cfg.ctx)} context`)}
        {:else}{t(`Chưa model nào chắc chắn vừa ${hwLabel} ở ${ctxLabel(app.cfg.ctx)} context`, `No model surely fits ${hwLabel} at ${ctxLabel(app.cfg.ctx)} context`)}{/if}
      </div>
      <div class="t-small c-secondary" style="margin-top:4px">
        {t(`Dung lượng cho model: ${fmt(cap, app.unit)}`, `Memory for the model: ${fmt(cap, app.unit)}`)}{h.fields.gpu_memory_fraction_default ? t(" (phần GPU được dùng mặc định)", " (the GPU's default share)") : ""}.
        {#if top}{t("Lớn nhất:", "Largest:")} <b class="c-primary">{modelName(top.model)}</b> · {top.quant}.{/if}
        {#if n.tight}{t(` ${n.tight} model hơi sát.`, ` ${n.tight} tight.`)}{/if}
        {t(` ${n.no_fit} không vừa.`, ` ${n.no_fit} don't fit.`)}
      </div>
    </div>
  </div>

  <div class="row find-tools">
    <label class="find-search"><Icon name="search" /><input class="input" type="search" placeholder={t("Lọc theo tên: qwen, gemma 31b…", "Filter by name: qwen, gemma 31b…")} aria-label={t("Lọc model theo tên", "Filter models by name")} bind:value={text} /></label>
    <div class="field"><div class="field-head"><span class="field-label">Quant</span></div><Segmented items={QUANTS} value={quant} label="Quant" onpick={(id) => (quant = id)} /></div>
    <div class="field"><div class="field-head"><span class="field-label">{t("Xếp theo", "Sort by")}</span></div>
      <Segmented sans items={[{ id: "size", label: t("Lớn nhất", "Largest") }, { id: "speed", label: t("Nhanh nhất", "Fastest") }, { id: "ctx", label: t("Context dài", "Longest context") }]} value={sort} label={t("Xếp theo", "Sort by")} onpick={(id) => (sort = id as F.SortKey)} /></div>
  </div>

  <section class="card find-list" aria-busy={busy} aria-label={t("Danh sách model", "Model list")}>
    <div class="find-row find-headrow" aria-hidden="true">
      <span></span><span>Model</span><span>{t(`Bộ nhớ ở ${ctxLabel(app.cfg.ctx)}`, `Memory at ${ctxLabel(app.cfg.ctx)}`)}</span><span>Quant</span><span>{t("Context tối đa", "Max context")}</span><span>token/s</span>
    </div>
    {#each list as r (r.model)}
      {@const s = Math.max(r.fit.capacityBytes, r.fit.used.high)}
      {@const k = vcls(r.verdict)}
      <button type="button" class="find-row" class:sel={sel === r.model} data-inspect onclick={() => open(r)} aria-label="{modelName(r.model)}: {verdictLabel(r.verdict)}, {r.quant}, {fmt(r.fit.used.typical, app.unit)}">
        <VerdictIcon v={r.verdict} />
        <span class="find-name"><b>{modelName(r.model)}</b>
          <span class="t-small c-tertiary">{meta(r)}{r.variants.length ? t(` · +${r.variants.length} bản đóng gói khác`, ` · +${r.variants.length} other builds`) : ""}{r.ctxCut ? t(` · tối đa ${ctxLabel(r.ctx)} ctx`, ` · max ${ctxLabel(r.ctx)} ctx`) : ""}{r.unverified ? " · " + F.unverifiedTag() : ""}{r.warning ? t(" · ⚠ có cảnh báo", " · ⚠ has a warning") : ""}</span></span>
        <span class="find-mem">
          <span class="find-bar" title="{t('Trọng số', 'Weights')} {fmt(r.fit.weights.typical, app.unit)} · KV {fmt(r.fit.kv.typical, app.unit)}">
            <i class="w" style="width:{pct(r.fit.weights.typical, s)}"></i><i class="k" style="left:{pct(r.fit.weights.typical, s)};width:{pct(r.fit.used.typical - r.fit.weights.typical, s)}"></i>
            <i class="cap" style="left:{pct(r.fit.capacityBytes, s)}"></i></span>
          <span class="t-mono-s" style="color:var(--status-{k})">{num1(r.fit.used.typical, app.unit)} {app.unit}{r.verdict === "no_fit" ? t(` (thiếu ≥ ${num1(over(r), app.unit)})`, ` (short ≥ ${num1(over(r), app.unit)})`) : ""}</span>
        </span>
        <span class="t-mono find-q">{r.quant}</span>
        <span class="t-mono find-ctx" title={t("Context dài nhất mà cả cận trên của ước lượng vẫn vừa", "The longest context where even the upper bound of the estimate fits")}><span class="m-label">{t("Context tối đa", "Max context")} </span>{maxText(r)}</span>
        <span class="t-mono find-tps" title={r.speed ? (r.speed.kind === "ceiling" ? t("Trần lý thuyết", "Theoretical ceiling") : t("Dự đoán từ số đo", "Predicted from measurements")) + `: ${RF.fmtTpsRange(r.speed.value)}` : t("Phần cứng chưa có băng thông", "The hardware has no bandwidth")}><span class="m-label">token/s </span>{tps(r)}</span>
      </button>
    {:else}
      <div class="pop-empty" style="padding:24px">{text ? t("Không model nào khớp bộ lọc.", "No model matches the filter.") : t("Không model nào vừa. Bật “Hiện cả model không vừa” để xem còn thiếu bao nhiêu.", "No model fits. Turn on “Show models that don't fit” to see how far off they are.")}</div>
    {/each}
    {#if shown.length > LIMIT && !more}<button type="button" class="btn ghost" style="margin:8px auto 12px" onclick={() => (more = true)}>{t(`Xem thêm ${shown.length - LIMIT} model`, `Show ${shown.length - LIMIT} more`)}<Icon name="chevron-down" /></button>{/if}
  </section>

  <div class="legend">
    <span class="row" style="gap:6px"><i class="sw sw-weights"></i>{t("Trọng số", "Weights")}</span><span class="row" style="gap:6px"><i class="sw sw-kv"></i>{t("KV cache + trạng thái", "KV cache + state")}</span>
    <span class="row" style="gap:6px"><i class="sw sw-upper"></i>{t("Dung lượng", "Capacity")}</span>
    <label class="row" style="gap:8px;cursor:pointer"><input type="checkbox" bind:checked={all} />{t(`Hiện cả model không vừa (${n.no_fit})`, `Show models that don't fit (${n.no_fit})`)}</label>
    <span class="end"><Icon name="info" size={14} />{t("Bấm một dòng để xem cách tính và mở các view khác.", "Click a row to see the arithmetic and open the other views.")}</span>
  </div>
  {@const unv = F.sharedUnverified(d, app.cfg.hw, [...new Set(rows.map((r) => r.quant))])}
  {#if unv.length}<div class="alert info" role="note"><Icon name="info" /><span>{t("Dùng dữ liệu chưa xác minh (chưa có số đo thật hoặc chưa qua kiểm chứng):", "Uses unverified data (no real measurement or not checked yet):")} {unv.join(", ")}.</span></div>{/if}
  <p class="t-small c-tertiary" style="margin:0">{F.SPEED_NOTE()} {t("Chưa tính buffer tính toán của runtime (log llama.cpp công khai ghi khoảng 0,15 đến hơn 4 GiB tuỳ -ub và context), nên dòng “vừa” sát dung lượng vẫn có thể thiếu.", "The runtime's compute buffer is not included (public llama.cpp logs show about 0.15 to over 4 GiB depending on -ub and context), so a “fits” row close to capacity can still run short.")}</p>
{/if}
