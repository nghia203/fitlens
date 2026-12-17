<!-- View 5 "Chọn quant": every quant × common contexts on one card, the best quant that surely fits. Numbers: one fitMemory per cell (matrix worker). -->
<script lang="ts">
  import { app, KVS } from "#lib/app.svelte.ts";
  import { askMatrix, latest } from "#lib/ask.ts";
  import Icon from "#lib/Icon.svelte";
  import Badge from "#lib/Badge.svelte";
  import ViewHead from "#lib/ViewHead.svelte";
  import CopyLink from "#lib/CopyLink.svelte";
  import Alert from "#lib/Alert.svelte";
  import ModelWarning from "#lib/ModelWarning.svelte";
  import { ctxLabel, gpuCount, num1, stackName, t, vcls } from "#lib/core.ts";
  import { engine, matrix as M } from "#lib/vm.ts";

  const d = app.data!;
  app.kvIn(KVS, "f16");
  app.bar = {
    fields: ["model", "hw", "kv"], kvs: KVS, gpus: true,
    advanced: [
      { label: t("Số sequence", "Sequences"), min: 1, get: () => String(app.cfg.seq), set: (v) => { if (Number(v) >= 1) app.cfg.seq = Math.floor(Number(v)); } },
      { label: "-ub (n_ubatch)", min: 1, get: () => String(app.cfg.ub), set: (v) => { if (Number(v) >= 1) app.cfg.ub = Math.floor(Number(v)); } },
      { label: "--swa-full", checkbox: true, get: () => (app.cfg.swa ? "1" : "0"), set: (v) => { app.cfg.swa = v === "1"; } },
      { label: "--no-kv-unified", checkbox: true, get: () => (app.cfg.nku ? "1" : "0"), set: (v) => { app.cfg.nku = v === "1"; } },
    ],
  };

  // The grid depends on everything but the picked cell (quant, ctx): picking a cell does not ask the worker again.
  // The answer keeps the config it was asked for: the grid's size follows the model, so new results must not meet an old config.
  let last = $state.raw<{ results: engine.FitResult[]; cfg: typeof app.cfg } | null>(null), error = $state<string | null>(null);
  const take = latest();
  const gridKey = $derived(JSON.stringify({ ...app.cfg, quant: "", ctx: 0 }));
  $effect(() => {
    void gridKey;
    const cfg = { ...app.cfg };
    take(askMatrix<{ results: engine.FitResult[] }>({ inputs: M.gridInputs(d, cfg), n: gpuCount(d, cfg) }), (x) => { last = { results: x.results, cfg }; error = null; }, (e) => { last = null; error = e.message; });
  });
  const results = $derived(last?.results ?? null);
  // Picking a cell changes quant and ctx only, which the grid does not depend on.
  const m = $derived(last ? M.buildMatrix(d, { ...last.cfg, quant: app.cfg.quant, ctx: app.cfg.ctx }, last.results, app.unit) : null);
  const bpw = (id: string) => d.quants.find((x) => x.id === id)!.entry.value as number;
  const h = $derived(d.hardware.find((x) => x.id === app.cfg.hw)!);
  const hwLabel = $derived(stackName(d, app.cfg, h));

  let open = $state(false);
  const onClose = () => { open = false; };
  const pick = (quant: string, ctx: number) => { app.cfg.quant = quant; app.cfg.ctx = ctx; open = true; };
  $effect(() => {
    if (!open || !m) return;
    const c = m.cells.flat().find((x) => x.quant === app.cfg.quant && x.ctx === app.cfg.ctx);
    if (!c) return;
    const ds = ["weights", "kv", "recurrent"].map((k) => c.details[k]).filter(Boolean);
    app.inspect({ title: `${c.quant} · ${ctxLabel(c.ctx)}`, details: ds, onClose, head: { label: t("Tổng cần", "Total needed"), value: c.typical.replace(/ (GB|GiB)$/, ""), unit: app.unit, sub: `${t("dải", "range")} ${c.range}` } });
  });
</script>

<ViewHead page="matrix.html"><CopyLink /></ViewHead>
{#if error}<Alert msg="{t('Không tính được cấu hình này', 'Cannot compute this setup')}: {error}" />
{:else if !m || !results}<div class="skel" style="height:220px"></div><div class="skel" style="height:140px"></div>
{:else}
  {@const cols = m.contexts.length}
  {@const col = Math.max(0, m.contexts.reduce((k, n, j) => (n <= app.cfg.ctx ? j : k), 0))}
  {@const rows = m.quants.map((_, i) => i).sort((a, b) => bpw(m.quants[b]) - bpw(m.quants[a]))}
  {@const best = rows.find((i) => m.cells[i][col].verdict === "fits")}
  <ModelWarning model={app.cfg.model} />
  {#if best != null}
    <div class="banner" style="display:flex;align-items:center;gap:16px"><Icon name="sparkles" size={20} />
      <div class="grow"><div class="t-body" style="font-weight:500"><b>{m.quants[best]}</b> {t(`là mức cao nhất chắc chắn vừa ở ${ctxLabel(m.contexts[col])} trên ${hwLabel}`, `is the highest quant that surely fits at ${ctxLabel(m.contexts[col])} on ${hwLabel}`)}</div>
        <div class="t-small c-secondary">{t("Cần", "Needs")} {m.cells[best][col].typical} ({t("dải", "range")} {m.cells[best][col].range}){app.ctxNote}</div></div>
      {#if app.cfg.quant === m.quants[best] && app.cfg.ctx === m.contexts[col]}<Badge v="accent" text={t("Đang dùng", "In use")} />
      {:else}<button type="button" class="btn primary" onclick={() => pick(m.quants[best], m.contexts[col])}>{t("Dùng", "Use")} {m.quants[best]} · {ctxLabel(m.contexts[col])}</button>{/if}
    </div>
  {:else}
    <div class="alert info" role="status"><Icon name="info" />{t(`Không quant nào chắc chắn vừa ở ${ctxLabel(m.contexts[col])} trên ${hwLabel}.`, `No quant surely fits at ${ctxLabel(m.contexts[col])} on ${hwLabel}.`)}{app.ctxNote}</div>
  {/if}
  <section class="card pad" style="gap:16px;overflow-x:auto">
    <div role="grid" aria-label="Quant × context" style="display:grid;grid-template-columns:minmax(150px,1.2fr) repeat({cols},minmax(84px,1fr));gap:6px;min-width:{150 + cols * 90}px">
      <div role="columnheader" class="t-overline c-tertiary" style="align-self:end;padding:0 4px 6px">Quant \ context</div>
      {#each m.contexts as n (n)}<div role="columnheader" class="t-mono-s c-secondary" style="text-align:center;align-self:end;padding-bottom:6px">{ctxLabel(n)}</div>{/each}
      {#each rows as i (i)}
        <div role="rowheader" style="display:flex;flex-direction:column;justify-content:center;padding:0 4px">
          <span class="t-mono" style="font-weight:500;color:var(--text-primary)">{m.quants[i]}</span>
          <span class="t-small c-tertiary">{bpw(m.quants[i]).toFixed(2)} bit · {t("trọng số", "weights")} {num1(results[i * cols].weights.typical, app.unit)} {app.unit}</span></div>
        {#each m.cells[i] as c (c.ctx)}
          {@const k = vcls(c.verdict)}
          {@const on = c.quant === app.cfg.quant && c.ctx === app.cfg.ctx}
          <button type="button" role="gridcell" aria-selected={on} onclick={() => pick(c.quant, c.ctx)} title="{c.quant} · {ctxLabel(c.ctx)}: {c.typical} ({t('dải', 'range')} {c.range})"
            style="display:flex;flex-direction:column;align-items:center;justify-content:center;gap:2px;padding:10px 4px;border-radius:8px;background:var(--status-{k}-subtle);border:{on ? '2px solid var(--accent)' : `1px ${k === 'tight' ? 'dashed' : 'solid'} var(--status-${k}-border)`}">
            <span class="t-mono" style="color:var(--status-{k});font-weight:500">{c.typical}</span><span class="t-mono-s c-tertiary">{c.range.replace(/ (GB|GiB)/g, "")}</span></button>
        {/each}
      {/each}
    </div>
  </section>
  <div class="legend"><Badge v="fits" /><Badge v="tight" /><Badge v="no_fit" />
    <span class="end"><Icon name="info" size={14} />{t("Ô viền đứt: kết quả phụ thuộc sai số của engine. Bấm ô để chọn quant và context.", "Dashed cells: the result depends on the engine's error. Click a cell to pick the quant and context.")}</span>
    {#if m.cells.flat().some((c) => c.unverified)}<Badge v="unverified" />{/if}</div>
{/if}
