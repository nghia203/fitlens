<!-- The shared config bar (model, hardware, quant, context, KV). Pickers show the verdict of each option for the current config. -->
<script lang="ts">
  import Picker from "./Picker.svelte";
  import Segmented from "./Segmented.svelte";
  import CtxSlider from "./CtxSlider.svelte";
  import Icon from "./Icon.svelte";
  import { app, KVS } from "./app.svelte.ts";
  import { byGeneration, ctxLabel, familyOf, FEATURED, HW_TABS, hwGroup, hwMeta, modelLogo, modelMeta, modelName, quickFit, shortHw, UNVERIFIED, type KvDtype } from "./core.ts";

  const d = $derived(app.data!);
  const c = $derived(app.cfg);
  const fit = (over: { model?: string; hw?: string }) => quickFit(d, { ...c, ...over, seq: 1 })?.verdict ?? null;
  const models = $derived(d.models.map((m) => ({ id: m.id, main: modelName(m.id), meta: modelMeta(m) + (m.status === "provisional" ? ` · ${UNVERIFIED}` : ""),
    group: familyOf(m.id), logo: modelLogo(m.id), keywords: m.id, verdict: () => fit({ model: m.id }) })));
  const hws = $derived([...d.hardware].sort(byGeneration).map((h) => ({ id: h.id, main: shortHw(h), meta: hwMeta(h) + (h.status === "provisional" ? ` · ${UNVERIFIED}` : ""),
    group: hwGroup(h.id), ic: "microchip", keywords: `${h.name} ${h.vendor ?? ""}`, verdict: () => fit({ hw: h.id }) })));
  const quants = $derived([...d.quants].sort((a, b) => (a.entry.value as number) - (b.entry.value as number))
    .map((x) => ({ id: x.id, label: x.id, title: `${x.entry.value} bit/trọng số` })));
  const maxCtx = $derived((d.models.find((m) => m.id === c.model)?.fields.max_context?.value as number | undefined) ?? 262144);
  const hwName = $derived(shortHw(d.hardware.find((h) => h.id === c.hw)!));

  let sheet = $state(false); // phone: the bar opens as a bottom sheet from the summary chips
</script>

<div class="config-summary">
  <div class="row"><span class="field-label">Cấu hình</span><button type="button" class="edit" onclick={() => (sheet = true)}>Sửa</button></div>
  <div class="chips">{#each [modelName(c.model), hwName, c.quant, ctxLabel(c.ctx), `KV ${c.kv}`] as t (t)}<span class="chip">{t}</span>{/each}</div>
</div>
{#if sheet}<div class="scrim cfg-scrim" style="z-index:49" aria-hidden="true" onclick={() => (sheet = false)}></div>{/if}
<div class="configbar" class:open={sheet} id="configbar" role="group" aria-label="Cấu hình">
  <div class="sheet-head"><div class="row" style="justify-content:space-between"><span class="t-h3">Cấu hình</span>
    <button type="button" class="btn icon" title="Đóng" aria-label="Đóng" onclick={() => (sheet = false)}><Icon name="x" /></button></div></div>
  <Picker f="model" label="Model" cls="f-model" mono items={models} value={c.model} placeholder="Tìm model…" sheetTitle="Chọn model"
    sheetSub="Kết luận trên {hwName} · {c.quant} · {ctxLabel(c.ctx)}" onpick={(id) => app.setModel(id)} />
  <Picker f="hw" label="Phần cứng" cls="f-hw" items={hws} value={c.hw} placeholder="Tìm GPU, chip…" tabs={HW_TABS} pinned={{ label: "Phổ biến", ids: FEATURED }}
    sheetTitle="Chọn phần cứng" sheetSub="Kết luận cho {modelName(c.model)} · {c.quant} · {ctxLabel(c.ctx)}" onpick={(id) => (c.hw = id)} />
  <div class="field" data-f="quant"><div class="field-head"><span class="field-label">Quant trọng số</span></div>
    <Segmented items={quants} value={c.quant} label="Quant trọng số" onpick={(id) => (c.quant = id)} /></div>
  <div class="field" data-f="ctx"><div class="field-head"><span class="field-label">Context</span><span class="ctx-val">{ctxLabel(c.ctx)} token</span></div>
    <CtxSlider value={c.ctx} max={maxCtx} onpick={(n) => (c.ctx = n)} /></div>
  <div class="field" data-f="kv"><div class="field-head"><span class="field-label">KV</span></div>
    <div class="select"><select aria-label="KV dtype" bind:value={c.kv}>{#each KVS as k (k)}<option value={k as KvDtype}>{k}</option>{/each}</select><Icon name="chevron-down" size={14} /></div></div>
</div>
