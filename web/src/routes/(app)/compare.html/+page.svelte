<!-- View 8 "So sánh cấu hình": up to 3 columns on one scale. Each column: buildCurve + buildRoofline in the worker → buildColumn (compare.ts). -->
<script lang="ts">
  import { untrack } from "svelte";
  import { app } from "#lib/app.svelte.ts";
  import { ask, latest } from "#lib/ask.ts";
  import { hwItems, modelItems } from "#lib/items.ts";
  import Icon from "#lib/Icon.svelte";
  import Badge from "#lib/Badge.svelte";
  import VerdictIcon from "#lib/VerdictIcon.svelte";
  import ViewHead from "#lib/ViewHead.svelte";
  import CopyLink from "#lib/CopyLink.svelte";
  import Alert from "#lib/Alert.svelte";
  import Picker from "#lib/Picker.svelte";
  import Select from "#lib/Select.svelte";
  import FitBar from "#lib/FitBar.svelte";
  import { clampContext, fitInput, gpuCount, HW_TABS, MAX_GPUS, quantsFor, rangeGB, t, vcls, verdictLabel, type CurveResult } from "#lib/core.ts";
  import { compare as C, roofline as RF } from "#lib/vm.ts";

  const d = app.data!;
  app.bar = null; // every column carries its own config
  // No columns in the URL: start from the shared config (the one the other views carried here) and a copy of it.
  const q = new URLSearchParams(app.getAll("c").map((c) => ["c", c]));
  if (app.get("pin")) q.set("pin", app.get("pin")!);
  if (!q.getAll("c").length) { const c = [app.cfg.model, app.cfg.hw, app.cfg.quant, app.cfg.ctx, app.cfg.ngpu].join(","); q.append("c", c); q.append("c", c); }
  const p0 = C.parseConfigs(q, d);
  let configs = $state(p0.configs), pin = $state(p0.pin);
  let selected = $state<string | null>(app.get("sel")); // "<column>:<detail key>"
  // The pinned column is also the shared config the other views open with.
  $effect(() => {
    const ps = C.configParams(configs, pin);
    app.set("c", ps.filter(([k]) => k === "c").map(([, v]) => v));
    app.set("pin", ps.find(([k]) => k === "pin")?.[1] ?? null);
    app.set("sel", selected);
    const { model, hw, quant, ctx, ngpu } = configs[pin];
    // Writes only: a new config on a view change must not run this again, or the columns land in the next view's query and its
    // links open on the pinned column instead of the config picked there.
    untrack(() => Object.assign(app.cfg, { model, hw, quant, ctx, ngpu }));
  });

  let cols = $state.raw<(C.Column | string)[]>([]);
  const take = latest();
  $effect(() => {
    const cs = configs.map((c) => ({ ...c })), unit = app.unit;
    take(Promise.all(cs.map(async (c) => {
      try {
        const modelMax = d.models.find((x) => x.id === c.model)!.fields.max_context?.value as number | undefined;
        if (!modelMax) throw new Error(t("hồ sơ model chưa có max_context", "the model profile has no max_context yet"));
        const [{ curve }, { roofline }] = await Promise.all([
          ask<{ curve: CurveResult }>({ curve: { input: fitInput(d, C.asConfig(c)), modelMax, n: gpuCount(d, c) } }),
          ask<{ roofline: RF.Roofline }>({ roofline: RF.rooflineInput(d, c) }),
        ]);
        return C.buildColumn(d, c, curve, roofline, unit);
      } catch (e) { return `${t("Không tính được", "Cannot compute")}: ${(e as Error).message}`; }
    })), (x) => { cols = x; }, () => {});
  });
  const notes = $derived(configs.map((c) => clampContext(d, C.asConfig(c))));
  const ok = $derived(cols.filter((c): c is C.Column => typeof c !== "string"));
  const scale = $derived(ok.length ? C.sharedScale(ok) : { bytes: 1, tps: 1 });
  const pinned = $derived(typeof cols[pin] === "object" ? (cols[pin] as C.Column) : null);
  const LETTER = "ABC";
  const models = modelItems(d.models), hws = hwItems(d);
  const GPUS = Array.from({ length: MAX_GPUS }, (_, k) => ({ id: String(k + 1), label: `× ${k + 1}` }));

  const onClose = () => { selected = null; };
  $effect(() => {
    if (!selected) return;
    const [ci, key] = selected.split(":");
    const col = cols[Number(ci)];
    if (typeof col !== "object" || !col) return;
    const det = col.details[key as C.DetailKey];
    app.inspect({ title: `${LETTER[Number(ci)]} · ${det.title}`, details: [det], onClose });
  });
  const add = () => { configs = C.addConfig(configs, pin); };
  const drop = (i: number) => { configs = configs.filter((_, k) => k !== i); pin = pin === i ? 0 : pin > i ? pin - 1 : pin; selected = null; };
</script>

<ViewHead page="compare.html">
  <button type="button" class="btn" disabled={configs.length >= C.MAX_CONFIGS} title={configs.length >= C.MAX_CONFIGS ? t(`Tối đa ${C.MAX_CONFIGS} cấu hình`, `At most ${C.MAX_CONFIGS} setups`) : t("Thêm bản sao của cấu hình đang ghim", "Add a copy of the pinned setup")} onclick={add}><Icon name="plus" />{t("Thêm cấu hình", "Add setup")}</button>
  <CopyLink />
</ViewHead>
{#if !cols.length}<div class="skel" style="height:220px"></div><div class="skel" style="height:140px"></div>
{:else}
  <div class="legend">
    {#each [["weights", t("Trọng số", "Weights")], ["kv", "KV cache"], ["recurrent", t("Trạng thái hồi quy", "Recurrent state")]] as [p, l] (p)}<span class="row" style="gap:6px"><i class="sw sw-{p}"></i>{l}</span>{/each}
    <span class="row" style="gap:6px"><i class="sw sw-upper"></i>{t("Trần băng thông", "Bandwidth ceiling")}</span>
    <span class="end"><Icon name="info" size={14} />{t("Cùng một thang cho mọi cột · KV f16, batch 1 như số đo tốc độ", "One scale for every column · KV f16, batch 1 as in the speed measurements")}</span>
  </div>
  <div class="grid-{Math.max(configs.length, 2) === 2 ? '2' : '3'}" style="align-items:start">
    {#each configs as c, i (i)}
      {@const isPin = i === pin}
      {@const diff = isPin ? [] : C.diffKeys(c, configs[pin])}
      {@const col = cols[i]}
      {@const u = app.unit}
      <section class="card pad-m" class:sel={isPin} style="gap:16px" aria-label="{t('Cấu hình', 'Setup')} {LETTER[i]}">
        <div class="row" style="gap:10px">
          <span class="picker-logo" style="width:32px;height:32px;font-weight:600;{isPin ? 'background:var(--accent-subtle);color:var(--accent)' : ''}">{LETTER[i]}</span>
          <span class="t-h4 grow">{t("Cấu hình", "Setup")} {LETTER[i]}</span>
          {#if isPin}<Badge v="accent" text={t("Đã ghim", "Pinned")} />
          {:else}<button type="button" class="btn ghost s icon" title={t("Ghim làm mốc so sánh", "Pin as the baseline")} aria-label={t("Ghim làm mốc so sánh", "Pin as the baseline")} onclick={() => { pin = i; selected = null; }}><Icon name="pin" /></button>{/if}
          {#if configs.length > 1}<button type="button" class="btn ghost s icon" title="{t('Bỏ cấu hình', 'Remove setup')} {LETTER[i]}" aria-label="{t('Bỏ cấu hình', 'Remove setup')} {LETTER[i]}" onclick={() => drop(i)}><Icon name="x" /></button>{/if}
        </div>
        <div style="display:flex;flex-direction:column;gap:10px">
          <Picker label="Model" items={models} value={c.model} placeholder={t("Tìm model", "Search models")} cls={diff.includes("model") ? "diff" : ""} title={diff.includes("model") ? t("Khác cấu hình đang ghim", "Differs from the pinned setup") : undefined} onpick={(v) => (c.model = v)} />
          <Picker label={t("Phần cứng", "Hardware")} items={hws} value={c.hw} tabs={HW_TABS()} placeholder={t("Tìm phần cứng", "Search hardware")} cls={diff.includes("hw") ? "diff" : ""} title={diff.includes("hw") ? t("Khác cấu hình đang ghim", "Differs from the pinned setup") : undefined} onpick={(v) => { c.hw = v; c.ngpu = gpuCount(d, { hw: v, ngpu: c.ngpu }); }} />
          {#if gpuCount(d, { hw: c.hw, ngpu: 2 }) === 2}
            <div class="field" data-f="ngpu" class:diff={diff.includes("ngpu")} title={diff.includes("ngpu") ? t("Khác cấu hình đang ghim", "Differs from the pinned setup") : undefined}><div class="field-head"><span class="field-label">{t("Số GPU", "GPUs")}</span></div>
              <Select items={GPUS} value={String(c.ngpu)} onpick={(v) => (c.ngpu = Number(v))} label={t("Số GPU cùng loại", "Number of identical GPUs")} /></div>
          {/if}
          <div class="field" class:diff={diff.includes("quant")} title={diff.includes("quant") ? t("Khác cấu hình đang ghim", "Differs from the pinned setup") : undefined}><div class="field-head"><span class="field-label">Quant</span></div>
            <Select items={quantsFor(d.quants, c.model).map((x) => ({ id: x.id, label: `${x.id} · ${+(x.entry.value as number).toFixed(2)} bit` }))} value={c.quant} onpick={(v) => (c.quant = v)} label="Quant" /></div>
          <div class="field" class:diff={diff.includes("ctx")} title={diff.includes("ctx") ? t("Khác cấu hình đang ghim", "Differs from the pinned setup") : undefined}><div class="field-head"><span class="field-label">Context</span></div>
            <input class="input mono" type="number" min="1" step="1" value={String(c.ctx)} aria-label={t("Context (token)", "Context (tokens)")} onchange={(e) => { if (Number(e.currentTarget.value) >= 1) c.ctx = Math.floor(Number(e.currentTarget.value)); }} /></div>
        </div>
        {#if typeof col === "string"}<Alert msg={col} />
        {:else if col}
          {@const v = col.view}
          {@const r = col.roof}
          {@const pc = (x: number) => `${Math.min(100, (x / scale.tps) * 100)}%`}
          <div class="row" style="gap:10px;align-items:flex-start"><VerdictIcon v={v.verdict} />
            <div class="grow"><div class="verdict-title {vcls(v.verdict)}" style="font-size:16px;line-height:22px">{verdictLabel(v.verdict)}</div>
              <div class="t-mono-s c-tertiary">{t("cần", "needs")} {rangeGB(v.band, u)}{notes[i]}</div></div>
            {#if col.unverified}<Badge v="unverified" />{/if}
          </div>
          <FitBar segments={v.segments.filter((s) => s.part !== "free")} capacity={v.capacity} band={v.band} unit={u} capLabel="{(v.capacity / (u === 'GB' ? 1e9 : 2 ** 30)).toFixed(0)} {u}"
            scale={scale.bytes} height={28} showBand={false} onpick={(p) => (selected = `${i}:mem.${p}`)} />
          <div class="kv-table">
            {#each C.rows(col, pinned ?? col, u, isPin || !pinned) as row, k (k)}
              <button type="button" class="kv-row" style="grid-template-columns:minmax(80px,1fr) minmax(0,2fr);text-align:left" data-inspect="1" onclick={() => (selected = `${i}:${row.key}`)}>
                <span class="t-small c-secondary">{row.label}</span><span class="v" style="white-space:normal">{row.value}{#if row.delta}<span class="t-mono-s c-tertiary">{" " + row.delta}</span>{/if}</span></button>
            {/each}
          </div>
          <button type="button" style="display:flex;flex-direction:column;gap:6px;text-align:left" data-inspect="1" aria-label={t(`Tốc độ decode, trần ${r.upper.typical.toFixed(0)} token/s`, `Decode speed, ceiling ${r.upper.typical.toFixed(0)} tokens/s`)}
            onclick={() => (selected = `${i}:${r.predicted ? "speed.predicted" : "speed.upper"}`)}>
            <div class="row t-small c-secondary"><span class="grow">{t("Tốc độ decode", "Decode speed")}</span><span class="t-mono-s">{r.predicted ? `${r.predicted.typical.toFixed(0)} tok/s` : t("chỉ có trần", "ceiling only")}</span></div>
            <div style="position:relative;height:10px;border-radius:5px;background:var(--bg-hover)">
              {#if r.predicted}<i style="position:absolute;left:0;top:0;bottom:0;width:{pc(r.predicted.typical)};border-radius:5px;background:var(--data-weights)"></i>
                <i style="position:absolute;top:2px;bottom:2px;left:{pc(r.predicted.low)};width:calc({pc(r.predicted.high)} - {pc(r.predicted.low)});background:var(--data-band);opacity:.5"></i>{/if}
              <i style="position:absolute;top:-4px;bottom:-4px;width:3px;border-radius:1px;left:calc({pc(r.upper.typical)} - 1px);background:var(--data-capacity)" title={t("Trần băng thông", "Bandwidth ceiling")}></i>
            </div>
            <div class="row t-mono-s c-tertiary"><span class="grow">0</span><span>{scale.tps.toFixed(0)} tok/s</span></div>
          </button>
        {/if}
      </section>
    {/each}
  </div>
{/if}
