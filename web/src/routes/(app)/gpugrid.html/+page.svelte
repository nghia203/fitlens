<!-- View 4 "Nhiều GPU · offload": one card per device, the llama-server command, the layer → device strip. Numbers: buildGrid (gpugrid.ts) in the worker. -->
<script lang="ts">
  import { untrack } from "svelte";
  import { app, KVS } from "#lib/app.svelte.ts";
  import { ask, latest } from "#lib/ask.ts";
  import { hwItems } from "#lib/items.ts";
  import Icon from "#lib/Icon.svelte";
  import Badge from "#lib/Badge.svelte";
  import VerdictIcon from "#lib/VerdictIcon.svelte";
  import ViewHead from "#lib/ViewHead.svelte";
  import Alert from "#lib/Alert.svelte";
  import ModelWarning from "#lib/ModelWarning.svelte";
  import Picker from "#lib/Picker.svelte";
  import { HW_TABS, modelName, num1, shortHw, t } from "#lib/core.ts";
  import { gpugrid as G, run as R } from "#lib/vm.ts";

  const d = app.data!;
  const hwIds = d.hardware.map((h) => h.id);
  app.kvIn(KVS, "f16");
  const parseList = (s: string | null) => {
    const xs = (s ?? "").split(",").filter((x) => x.trim() !== "").map(Number);
    return xs.length && xs.every((x) => x >= 0 && Number.isFinite(x)) ? xs : null;
  };
  const g0 = (app.get("gpus") ?? "").split(",").filter((id) => hwIds.includes(id));
  const n0 = app.get("ngl");
  let gpus = $state(g0.length ? g0 : [app.cfg.hw, app.cfg.hw]);
  let ts = $state(parseList(app.get("ts")));
  // llama.cpp convention: any ngl above n_layer offloads every layer and the output.
  let ngl = $state(n0 !== null && n0 !== "" && Number(n0) >= 0 ? Math.floor(Number(n0)) : 999);
  let ram = $state(Number(app.get("ram")) > 0 ? Number(app.get("ram")) : null);
  let sel = $state<string | null>(app.get("sel")); // "<cell index>.<part>"
  const cfg = $derived<G.GridConfig>({ ...app.cfg, gpus: [...gpus], ts, ngl, ram });
  $effect(() => {
    // The other views read the grid as hw × ngpu. Writes only: a new config on a view change must not run this again.
    const s = G.stackOf(gpus);
    untrack(() => { app.cfg.hw = s.hw; app.cfg.ngpu = s.ngpu; });
    app.set("gpus", gpus.join(","));
    app.set("ngl", String(ngl));
    app.set("ts", ts?.join(",") ?? null);
    app.set("ram", ram == null ? null : String(ram));
    app.set("sel", sel);
  });

  app.bar = {
    fields: ["model", "quant", "ctx", "kv"], kvs: KVS, extra: numFields,
    advanced: [
      { label: t("RAM máy (GB)", "System RAM (GB)"), min: 1, placeholder: t("chưa nhập", "not entered"), get: () => (ram == null ? "" : String(ram)), set: (v) => { ram = Number(v) > 0 ? Number(v) : null; } },
      { label: t("Số sequence", "Sequences"), min: 1, get: () => String(app.cfg.seq), set: (v) => { if (Number(v) >= 1) app.cfg.seq = Math.floor(Number(v)); } },
      { label: "-ub (n_ubatch)", min: 1, get: () => String(app.cfg.ub), set: (v) => { if (Number(v) >= 1) app.cfg.ub = Math.floor(Number(v)); } },
      { label: "--swa-full", checkbox: true, get: () => (app.cfg.swa ? "1" : "0"), set: (v) => { app.cfg.swa = v === "1"; } },
      { label: "--no-kv-unified", checkbox: true, get: () => (app.cfg.nku ? "1" : "0"), set: (v) => { app.cfg.nku = v === "1"; } },
    ],
    advancedNote: t("RAM dùng cho layer chạy trên CPU khi -ngl nhỏ hơn số layer.", "RAM is used by the layers that run on the CPU when -ngl is below the layer count."),
  };

  let result = $state.raw<G.GridResult | null>(null), error = $state<string | null>(null);
  const take = latest();
  $effect(() => {
    take(ask<{ grid: G.GridResult }>({ grid: G.gridInput(d, cfg) }),
      (x) => { result = x.grid; error = null; if (sel && !x.grid.cells[Number(sel.split(".")[0])]) sel = null; },
      (e) => { result = null; error = e.message; });
  });
  const notes = $derived(app.ctxNote + (ts && ts.length !== gpus.length ? t(` Tỉ lệ chia cần ${gpus.length} số, đang dùng dung lượng từng GPU.`, ` The split needs ${gpus.length} numbers; each GPU's capacity is used instead.`) : ""));
  const command = $derived.by(() => {
    const c = cfg, m = d.models.find((x) => x.id === c.model)!;
    const file = app.local && c.model === app.local.model.id ? app.local.summary.file : `${modelName(c.model)}-${c.quant}.gguf`;
    return R.llamaServer({ file, layers: m.fields.num_hidden_layers.value as number, kv: c.kv, ctx: c.ctx, seq: c.seq, ub: c.ub, swa: c.swa, nku: c.nku, ngl: c.ngl, ts: G.tensorSplit(d, c) }).text;
  });
  const copy = (text: string) => navigator.clipboard?.writeText(text).then(() => app.toast(t("Đã sao chép lệnh", "Command copied")), () => app.toast(t("Không sao chép được", "Could not copy")));
  const hws = hwItems(d);

  // The device verdict worst-first for the header; "open"/"no_capacity" read as tight (no claim of fit).
  const rank = (c: G.Cell) => ({ no_fit: 0, tight: 1, open: 2, no_capacity: 3, fits: 4 })[c.verdict];
  const asVerdict = (c: G.Cell) => (c.verdict === "no_fit" ? "no_fit" : c.verdict === "fits" ? "fits" : "tight");
  const colors = ["var(--data-weights)", "var(--data-kv)", "var(--data-recurrent)", "var(--data-sliding)", "var(--accent)", "var(--data-kv-2)"];
  const color = (c: G.Cell) => (c.device === "cpu" ? "var(--text-tertiary)" : colors[(c.device as number) % colors.length]);

  const onClose = () => { sel = null; };
  $effect(() => {
    const r = result, u = app.unit;
    if (!sel || !r) return;
    const [i, part] = sel.split(".") as [string, G.PartKey];
    if (!r.cells[Number(i)]) return;
    const det = G.cellDetails(d, cfg, r, Number(i), u)[part];
    app.inspect({ title: det.title, details: [det], onClose });
  });
  const addGpu = () => { gpus.push(gpus[gpus.length - 1]); ts = null; };
</script>

{#snippet numFields()}
  <div class="field f-num"><div class="field-head"><span class="field-label">-ngl</span></div>
    <input class="input mono" value={String(ngl)} aria-label={t("Số layer lên GPU (-ngl)", "Layers on the GPU (-ngl)")} style="width:100%"
      onchange={(e) => { const v = e.currentTarget.value.trim(); if (v !== "" && Number(v) >= 0) ngl = Math.floor(Number(v)); e.currentTarget.value = String(ngl); }} /></div>
  <div class="field f-num"><div class="field-head"><span class="field-label">-ts</span></div>
    <input class="input mono" value={ts?.join(",") ?? ""} placeholder={G.tensorSplit(d, cfg).join(",")} aria-label={t("Tỉ lệ chia (-ts)", "Tensor split (-ts)")} style="width:100%"
      onchange={(e) => { ts = parseList(e.currentTarget.value.trim()); e.currentTarget.value = ts?.join(",") ?? ""; }} /></div>
{/snippet}
{#snippet sub(i: number, k: G.PartKey, sw: string, label: string, val: string)}
  <button type="button" class="row" style="gap:8px;font-size:13px;color:var(--text-secondary);text-align:left;padding:2px 0" data-inspect="1" onclick={() => (sel = `${i}.${k}`)}>
    <i class="sw sw-{sw}" aria-hidden="true"></i><span class="grow">{label}</span><span class="t-mono-s" style="color:var(--text-primary)">{val}</span></button>
{/snippet}

<ViewHead page="gpugrid.html">
  <button type="button" class="btn" onclick={addGpu}><Icon name="plus" />{t("Thêm GPU", "Add GPU")}</button>
  <button type="button" class="btn" onclick={() => copy(command)}><Icon name="copy" />{t("Sao chép lệnh", "Copy command")}</button>
</ViewHead>
{#if error}<Alert msg="{t('Không tính được cấu hình này', 'Cannot compute this setup')}: {error}" />
{:else if !result}<div class="skel" style="height:220px"></div><div class="skel" style="height:140px"></div>
{:else}
  {@const r = result}
  {@const u = app.unit}
  {@const order = [...r.cells.keys()].filter((i) => r.cells[i].device !== "cpu").concat(r.cells.findIndex((c) => c.device === "cpu")).filter((i) => i >= 0)}
  {@const worst = [...r.cells].sort((a, b) => rank(a) - rank(b))[0]}
  <ModelWarning model={app.cfg.model} />
  <section class="card pad" style="gap:16px">
    <div class="verdict-row"><VerdictIcon v={asVerdict(worst)} large />
      <div class="grow"><div class="verdict-title {asVerdict(worst) === 'no_fit' ? 'nofit' : asVerdict(worst)}">{G.summary(d, cfg, r, u).split(". ")[0]}{#if G.isUnverified(d, cfg)}<Badge v="unverified" />{/if}</div>
        <p class="verdict-text">{gpus.length} GPU{t("", gpus.length === 1 ? "" : "s")} · {t("trọng số", "weights")} {num1(r.weights.typical, u)} {u} ({t("dải", "range")} {num1(r.weights.low, u)} – {num1(r.weights.high, u)}).{notes}</p></div>
    </div>
    <div class="code" style="flex-direction:row;align-items:center;gap:12px"><span class="grow k">{command}</span>
      <button type="button" class="btn ghost s icon" title={t("Sao chép lệnh", "Copy command")} aria-label={t("Sao chép lệnh", "Copy command")} onclick={() => copy(command)}><Icon name="copy" /></button></div>
  </section>
  <div class="grid-{Math.min(4, Math.max(3, order.length))}">
    {#each order as i (i)}
      {@const c = r.cells[i]}
      {@const ct = G.cellText(d, cfg, c, u)}
      {@const capH = 120}
      {@const scale = Math.max(c.capacity ?? 0, c.known.high) || 1}
      {@const used = c.weights ? c.known.typical : c.kv.typical + (c.recurrent?.typical ?? 0)}
      <section class="card pad-m" class:sel={sel?.startsWith(`${i}.`)} style="gap:14px" aria-label={ct.name}>
        {#if c.device === "cpu"}
          <div class="row" style="gap:8px"><span class="picker-logo"><Icon name="server" /></span><div class="grow">
            <div class="t-body" style="font-weight:500">CPU / RAM</div><div class="t-small c-tertiary">{t("Offload · chậm", "Offload · slow")}</div></div></div>
        {:else}
          {@const dev = c.device as number}
          <div class="row" style="gap:8px;align-items:flex-end">
            <Picker label="GPU {dev}" items={hws} value={gpus[dev]} tabs={HW_TABS()} placeholder={t("Tìm phần cứng", "Search hardware")} cls="grow" onpick={(id) => (gpus[dev] = id)} />
            {#if gpus.length > 1}<button type="button" class="btn ghost icon" title="{t('Bỏ', 'Remove')} GPU {dev}" aria-label="{t('Bỏ', 'Remove')} GPU {dev}" onclick={() => { gpus.splice(dev, 1); ts = null; sel = null; }}><Icon name="x" /></button>{/if}
          </div>
        {/if}
        <div class="row" style="gap:16px;align-items:flex-end">
          <div style="position:relative;width:44px;height:{capH}px;border-radius:6px;border:1px dashed var(--border-strong);display:flex;flex-direction:column-reverse;overflow:hidden;flex:none">
            {#each ([["weights", c.weights?.typical ?? 0], ["kv", c.kv.typical], ["recurrent", c.recurrent?.typical ?? 0]] as const).filter(([, b]) => b > 0) as [p, b] (p)}
              <i style="height:{(b / scale) * capH}px;background:var(--data-{p});flex:none"></i>{/each}
          </div>
          <div class="grow" style="display:flex;flex-direction:column;gap:4px">
            <button type="button" class="t-small c-secondary" style="text-align:left" onclick={() => (sel = `${i}.layers`)}>{ct.layers}</button>
            <div class="t-num-m">{num1(used, u)}<small class="c-secondary">{c.capacity != null ? ` / ${num1(c.capacity, u)} ${u}` : ` ${u}`}</small></div>
            <div class="t-mono-s c-tertiary">{t("dải", "range")} {num1(c.known.low, u)} – {num1(c.known.high, u)}</div>
            <div>{#if c.verdict === "open"}<Badge v="tight" text={t("Chưa kết luận", "No verdict yet")} />{:else if c.verdict === "no_capacity"}<Badge v="tight" text={t("Chưa nhập RAM", "RAM not entered")} />{:else}<Badge v={c.verdict} />{/if}</div>
          </div>
        </div>
        <div style="display:flex;flex-direction:column;gap:2px">
          {@render sub(i, "weights", "weights", t("Trọng số", "Weights"), c.weights ? num1(c.weights.typical, u) : t("chưa có", "not known"))}
          {@render sub(i, "kv", "kv", "KV cache", num1(c.kv.typical, u))}
          {#if ct.recurrent}{@render sub(i, "recurrent", "recurrent", t("Hồi quy", "Recurrent"), c.recurrent ? num1(c.recurrent.typical, u) : t("chưa có", "not known"))}{/if}
          {@render sub(i, "capacity", "line", t("Dung lượng", "Capacity"), c.capacity != null ? num1(c.capacity, u) : t("chưa nhập", "not entered"))}
        </div>
      </section>
    {/each}
  </div>
  {@const n = r.cells.reduce((a, c) => a + c.layers.length, 0)}
  {@const owner = (() => { const o = new Array<G.Cell | undefined>(n); for (const c of r.cells) for (const l of c.layers) o[l] = c; return o; })()}
  <section class="card pad" style="gap:12px">
    <div class="section-head"><Icon name="layers" /><h2 class="t-h3">{t("Layer → thiết bị", "Layer → device")}</h2><span class="end">{t(`${n} layer · chia theo -ngl và -ts như llama.cpp`, `${n} layers · split by -ngl and -ts as llama.cpp does`)}</span></div>
    <div style="display:flex;gap:1px;height:20px;border-radius:4px;overflow:hidden">{#each owner as c, l (l)}<i style="flex:1;background:{c ? color(c) : 'var(--bg-hover)'}" title="Layer {l}"></i>{/each}</div>
    <div class="legend">
      {#each order as i (i)}
        {@const c = r.cells[i]}
        <button type="button" onclick={() => (sel = `${i}.layers`)}><i class="sw" style="background:{color(c)}"></i>{c.device === "cpu" ? "CPU" : `GPU ${c.device} · ${shortHw(d.hardware.find((h) => h.id === gpus[c.device as number])!)}`}<span class="rng">{c.layers.length ? G.spans(c.layers) : "—"}</span></button>
      {/each}
    </div>
  </section>
{/if}
