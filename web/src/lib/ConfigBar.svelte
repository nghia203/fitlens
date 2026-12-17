<!-- The shared config bar, drawn from the view's spec (app.bar): model, hardware, quant, context, KV, the view's own controls, the gear.
     With `verdicts`, the pickers show the verdict of each option for the current config. On phones: chips + a bottom sheet. -->
<script lang="ts">
  import Picker from "./Picker.svelte";
  import Segmented from "./Segmented.svelte";
  import CtxSlider from "./CtxSlider.svelte";
  import Select from "./Select.svelte";
  import Advanced from "./Advanced.svelte";
  import Icon from "./Icon.svelte";
  import GgufButton from "./GgufButton.svelte";
  import { app, type BarSpec } from "./app.svelte.ts";
  import { modelItems, hwItems } from "./items.ts";
  import { ctxLabel, FEATURED, gpuCount, HW_TABS, MAX_GPUS, modelName, quantsFor, quickFit, shortHw, stackName, t, UNVERIFIED, type Verdict } from "./core.ts";
  import { gpugrid as G } from "./vm.ts";

  let { s }: { s: BarSpec } = $props();
  const d = $derived(app.data!);
  const c = $derived(app.cfg);
  const fit = (over: { model?: string; hw?: string }): Verdict | null => {
    if (!s.verdicts) return null;
    const x = { model: over.model ?? c.model, hw: over.hw ?? c.hw, quant: c.quant, kv: c.kv, ctx: c.ctx, seq: 1 };
    if (!s.gpus) return quickFit(d, x)?.verdict ?? null;
    try { return G.fitGpus(d, { ...x, ngpu: c.ngpu }).fit.verdict; } catch { return null; } // each card as that many of it
  };
  const models = $derived(modelItems(s.models ?? d.models, s.verdicts ? (id) => fit({ model: id }) : undefined));
  const hws = $derived(hwItems(d, s.verdicts ? (id) => fit({ hw: id }) : undefined));
  const quants = $derived(s.quants ?? [...quantsFor(d.quants, c.model)].sort((a, b) => (a.entry.value as number) - (b.entry.value as number))
    .map((x) => ({ id: x.id, label: x.id, title: `${+(x.entry.value as number).toFixed(2)} ${t("bit/trọng số", "bits/weight")}${x.entry.status === "provisional" ? ` · ${UNVERIFIED()}` : ""}` })));
  const maxCtx = $derived((d.models.find((m) => m.id === c.model)?.fields.max_context?.value as number | undefined) ?? 262144);
  // With a GPU count: "2 × RTX 3090". Unified memory (Apple, APUs) is one device, so no count there.
  const n = $derived(s.gpus ? gpuCount(d, c) : 1);
  const stackable = $derived(!!s.gpus && gpuCount(d, { ...c, ngpu: 2 }) === 2);
  const hwRec = $derived(d.hardware.find((h) => h.id === c.hw) ?? d.hardware[0]);
  const hwName = $derived(s.gpus ? stackName(d, c, hwRec) : shortHw(hwRec));
  // The count follows the hardware: picking unified memory sets it to 1, and a count out of range is pulled back.
  $effect(() => { if (s.gpus && c.ngpu !== n) c.ngpu = n; });
  const chip = (k: string) => (k === "model" ? modelName(c.model) : k === "hw" ? hwName : k === "quant" ? c.quant : k === "ctx" ? ctxLabel(c.ctx) : `KV ${s.kvFixed ? "f16" : c.kv}`);
  let bar: HTMLDivElement;
  $effect(() => { if (app.cfgSheet) (bar.querySelector(".sheet-head button") as HTMLElement | null)?.focus(); });
</script>

<div class="config-summary">
  <div class="row"><span class="field-label">{t("Cấu hình", "Setup")}</span><button type="button" class="edit" onclick={() => (app.cfgSheet = true)}>{t("Sửa", "Edit")}</button></div>
  <div class="chips">{#each s.fields as k (k)}<span class="chip">{chip(k)}</span>{/each}</div>
</div>
{#if app.cfgSheet}<div class="scrim cfg-scrim" style="z-index:49" aria-hidden="true" onclick={() => (app.cfgSheet = false)}></div>{/if}
<div class="configbar" class:open={app.cfgSheet} id="configbar" role="group" aria-label={t("Cấu hình", "Setup")} bind:this={bar}>
  <div class="sheet-head"><span class="grab"></span><div class="row" style="justify-content:space-between"><span class="t-h3">{t("Cấu hình", "Setup")}</span>
    <button type="button" class="btn icon" title={t("Đóng", "Close")} aria-label={t("Đóng", "Close")} onclick={() => (app.cfgSheet = false)}><Icon name="x" /></button></div></div>
  {#each s.fields as k (k)}
    {#if k === "model"}
      <Picker f="model" label="Model" cls="f-model" mono items={models} value={c.model} placeholder={t("Tìm model…", "Search models…")} sheetTitle={t("Chọn model", "Pick a model")}
        sheetSub="{t("Kết luận trên", "Verdict on")} {hwName} · {c.quant} · {ctxLabel(c.ctx)}" onpick={(id) => (c.model = id)} />
      <div class="field" data-f="gguf"><div class="field-head"><span class="field-label">&nbsp;</span></div><GgufButton compact /></div>
    {:else if k === "hw"}
      <Picker f="hw" label={t("Phần cứng", "Hardware")} cls="f-hw" items={hws} value={c.hw} placeholder={t("Tìm GPU, chip…", "Search GPUs, chips…")} tabs={HW_TABS()} pinned={{ label: t("Phổ biến", "Popular"), ids: FEATURED }}
        sheetTitle={t("Chọn phần cứng", "Pick hardware")} sheetSub="{t("Kết luận cho", "Verdict for")} {modelName(c.model)} · {c.quant} · {ctxLabel(c.ctx)}{n > 1 ? t(` · ${n} GPU mỗi lựa chọn`, ` · ${n} GPUs of each`) : ""}" onpick={(id) => (c.hw = id)} />
      {#if stackable}
        <div class="field" data-f="ngpu"><div class="field-head"><span class="field-label">{t("Số GPU", "GPUs")}</span></div>
          <Select items={Array.from({ length: MAX_GPUS }, (_, k) => ({ id: String(k + 1), label: `× ${k + 1}` }))} value={String(n)} label={t("Số GPU cùng loại", "Number of identical GPUs")}
            title={t("Số GPU cùng loại trong máy; llama.cpp chia layer cho các GPU", "Identical GPUs in the machine; llama.cpp splits the layers across them")} onpick={(v) => (c.ngpu = Number(v))} /></div>
      {/if}
    {:else if k === "quant"}
      <div class="field" data-f="quant"><div class="field-head"><span class="field-label">{t("Quant trọng số", "Weight quant")}</span></div>
        <Segmented items={quants} value={c.quant} label={t("Quant trọng số", "Weight quant")} onpick={(id) => (c.quant = id)} /></div>
    {:else if k === "ctx"}
      <div class="field" data-f="ctx"><div class="field-head"><span class="field-label">Context</span><span class="ctx-val">{ctxLabel(c.ctx)} {t("token", "tokens")}</span></div>
        <CtxSlider value={c.ctx} max={maxCtx} onpick={(n) => (c.ctx = n)} /></div>
    {:else}
      <div class="field" data-f="kv"><div class="field-head"><span class="field-label">KV</span></div>
        {#if s.kvFixed}<Select items={[{ id: "f16", label: "f16" }]} value="f16" onpick={() => {}} label="KV dtype" disabled title={s.kvFixed} />
        {:else}<Select items={(s.kvs ?? []).map((x) => ({ id: x, label: x }))} value={c.kv} onpick={(v) => (c.kv = v as typeof c.kv)} label="KV dtype" />{/if}</div>
    {/if}
  {/each}
  {@render s.extra?.()}
  {#if s.advanced}<Advanced items={s.advanced} note={s.advancedNote} />{/if}
</div>
