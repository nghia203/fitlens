<!-- The shared config bar, drawn from the view's spec (app.bar): model, hardware, quant, context, KV, the view's own controls, the gear.
     With `verdicts`, the pickers show the verdict of each option for the current config. On phones: chips + a bottom sheet. -->
<script lang="ts">
  import Picker from "./Picker.svelte";
  import Segmented from "./Segmented.svelte";
  import CtxSlider from "./CtxSlider.svelte";
  import Select from "./Select.svelte";
  import Advanced from "./Advanced.svelte";
  import Icon from "./Icon.svelte";
  import { app, type BarSpec } from "./app.svelte.ts";
  import { byGeneration, ctxLabel, familyOf, FEATURED, HW_TABS, hwGroup, hwMeta, modelLogo, modelMeta, modelName, quickFit, shortHw, UNVERIFIED, type Verdict } from "./core.ts";

  let { s }: { s: BarSpec } = $props();
  const d = $derived(app.data!);
  const c = $derived(app.cfg);
  const fit = (over: { model?: string; hw?: string }): Verdict | null =>
    s.verdicts ? quickFit(d, { model: over.model ?? c.model, hw: over.hw ?? c.hw, quant: c.quant, kv: c.kv, ctx: c.ctx, seq: 1 })?.verdict ?? null : null;
  const models = $derived((s.models ?? d.models).map((m) => ({ id: m.id, main: modelName(m.id), group: familyOf(m.id), logo: modelLogo(m.id), keywords: m.id,
    meta: modelMeta(m) + (m.status === "provisional" ? ` · ${UNVERIFIED}` : "") + (m.warning ? " · ⚠ có cảnh báo" : ""), verdict: s.verdicts ? () => fit({ model: m.id }) : undefined })));
  const hws = $derived([...d.hardware].sort(byGeneration).map((h) => ({ id: h.id, main: shortHw(h), meta: hwMeta(h) + (h.status === "provisional" ? ` · ${UNVERIFIED}` : ""),
    group: hwGroup(h.id), ic: "microchip", keywords: `${h.name} ${h.vendor ?? ""}`, verdict: s.verdicts ? () => fit({ hw: h.id }) : undefined })));
  const quants = $derived(s.quants ?? [...d.quants].sort((a, b) => (a.entry.value as number) - (b.entry.value as number))
    .map((x) => ({ id: x.id, label: x.id, title: `${x.entry.value} bit/trọng số${x.entry.status === "provisional" ? " · chưa xác minh" : ""}` })));
  const maxCtx = $derived((d.models.find((m) => m.id === c.model)?.fields.max_context?.value as number | undefined) ?? 262144);
  const hwName = $derived(shortHw(d.hardware.find((h) => h.id === c.hw) ?? d.hardware[0]));
  const chip = (k: string) => (k === "model" ? modelName(c.model) : k === "hw" ? hwName : k === "quant" ? c.quant : k === "ctx" ? ctxLabel(c.ctx) : `KV ${c.kv}`);
  let bar: HTMLDivElement;
  $effect(() => { if (app.cfgSheet) (bar.querySelector(".sheet-head button") as HTMLElement | null)?.focus(); });
</script>

<div class="config-summary">
  <div class="row"><span class="field-label">Cấu hình</span><button type="button" class="edit" onclick={() => (app.cfgSheet = true)}>Sửa</button></div>
  <div class="chips">{#each s.fields as k (k)}<span class="chip">{chip(k)}</span>{/each}</div>
</div>
{#if app.cfgSheet}<div class="scrim cfg-scrim" style="z-index:49" aria-hidden="true" onclick={() => (app.cfgSheet = false)}></div>{/if}
<div class="configbar" class:open={app.cfgSheet} id="configbar" role="group" aria-label="Cấu hình" bind:this={bar}>
  <div class="sheet-head"><span class="grab"></span><div class="row" style="justify-content:space-between"><span class="t-h3">Cấu hình</span>
    <button type="button" class="btn icon" title="Đóng" aria-label="Đóng" onclick={() => (app.cfgSheet = false)}><Icon name="x" /></button></div></div>
  {#each s.fields as k (k)}
    {#if k === "model"}
      <Picker f="model" label="Model" cls="f-model" mono items={models} value={c.model} placeholder="Tìm model…" sheetTitle="Chọn model"
        sheetSub="Kết luận trên {hwName} · {c.quant} · {ctxLabel(c.ctx)}" onpick={(id) => (c.model = id)} />
    {:else if k === "hw"}
      <Picker f="hw" label="Phần cứng" cls="f-hw" items={hws} value={c.hw} placeholder="Tìm GPU, chip…" tabs={HW_TABS} pinned={{ label: "Phổ biến", ids: FEATURED }}
        sheetTitle="Chọn phần cứng" sheetSub="Kết luận cho {modelName(c.model)} · {c.quant} · {ctxLabel(c.ctx)}" onpick={(id) => (c.hw = id)} />
    {:else if k === "quant"}
      <div class="field" data-f="quant"><div class="field-head"><span class="field-label">Quant trọng số</span></div>
        <Segmented items={quants} value={c.quant} label="Quant trọng số" onpick={(id) => (c.quant = id)} /></div>
    {:else if k === "ctx"}
      <div class="field" data-f="ctx"><div class="field-head"><span class="field-label">Context</span><span class="ctx-val">{ctxLabel(c.ctx)} token</span></div>
        <CtxSlider value={c.ctx} max={maxCtx} onpick={(n) => (c.ctx = n)} /></div>
    {:else}
      <div class="field" data-f="kv"><div class="field-head"><span class="field-label">KV</span></div>
        {#if s.kvFixed}<Select items={[{ id: "f16", label: c.kv }]} value="f16" onpick={() => {}} label="KV dtype" disabled title={s.kvFixed} />
        {:else}<Select items={(s.kvs ?? []).map((x) => ({ id: x, label: x }))} value={c.kv} onpick={(v) => (c.kv = v as typeof c.kv)} label="KV dtype" />{/if}</div>
    {/if}
  {/each}
  {@render s.extra?.()}
  {#if s.advanced}<Advanced items={s.advanced} note={s.advancedNote} />{/if}
</div>
