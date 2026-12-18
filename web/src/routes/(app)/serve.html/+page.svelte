<!-- View 6 "Phục vụ · vLLM": weights, overhead, then the KV pool in blocks shared by the users. Numbers: buildServe (serve.ts) in the worker. -->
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
  import Segmented from "#lib/Segmented.svelte";
  import { DEFAULTS, gpuCount, isLocal, MAX_GPUS, num1, shortHw, t, type ModelRec } from "#lib/core.ts";
  import { run as R, serve as S, VLLM_DEFAULT_BLOCK_SIZE } from "#lib/vm.ts";
  import RunCommand from "#lib/RunCommand.svelte";
  import LogCompare from "#lib/LogCompare.svelte";
  import { runlog as RL } from "#lib/vm.ts";
  import type { RunLog } from "../../../../../ui/src/runlog.ts";

  const d = app.data!;
  const int = (key: string, min: number, dflt: number) => { const v = app.get(key); return v !== null && v !== "" && Number(v) >= min ? Math.floor(Number(v)) : dflt; };
  const urlUtil = Number(app.get("util"));
  const w0 = app.get("wdtype");
  let wdtype = $state(w0 && S.WEIGHT_DTYPES().some((w) => w.id === w0) ? w0 : S.WEIGHT_DTYPES()[0].id);
  let util = $state<number | null>(urlUtil > 0 && urlUtil <= 1 && urlUtil !== S.defaultUtil(d) ? urlUtil : null);
  let block = $state(int("block", 1, VLLM_DEFAULT_BLOCK_SIZE)), users = $state(int("users", 0, 32)), prompt = $state(int("prompt", 0, 4000)), output = $state(int("output", 0, 1000));
  let sel = $state<string | null>(app.get("sel")); // a PartKey or "u<index>"
  // The GPU count is vLLM's --tensor-parallel-size: identical cards, each holding its share of the model.
  const mla = $derived(d.models.find((m) => m.id === cfg.model)?.attention === "mla");
  const cfg = $derived<S.ServeConfig>({ model: app.cfg.model, hw: app.cfg.hw, kv: app.cfg.kv, wdtype, util, block, users, prompt, output, tp: gpuCount(d, app.cfg) });
  $effect(() => {
    app.set("wdtype", wdtype); app.set("block", String(block)); app.set("users", String(users)); app.set("prompt", String(prompt)); app.set("output", String(output));
    app.set("util", util == null ? null : String(util)); app.set("sel", sel);
  });

  // Models the vLLM pool model does not cover are left out of the list and named with the reason.
  let models = $state.raw<ModelRec[] | null>(null), excluded = $state.raw<{ id: string; error: string | null }[]>([]);
  ask<{ support: { id: string; error: string | null }[] }>({ support: d }).then(({ support }) => {
    // A GGUF file opened on this machine is a llama.cpp model: vLLM serves Hugging Face checkpoints, so it is not offered here.
    const ms = d.models.filter((m) => !isLocal(m.id) && support.find((s) => s.id === m.id)?.error == null);
    excluded = support.filter((s) => s.error != null);
    // No usable model: the default if vLLM covers it, else the largest covered model whose 16-bit weights take under 80% of the card.
    if (!ms.some((m) => m.id === app.cfg.model)) {
      const hw = d.hardware.find((h) => h.id === app.cfg.hw)!;
      const size = (m: ModelRec) => (m.fields.params_total?.value as number | undefined) ?? Infinity;
      const fb = ms.some((m) => m.id === DEFAULTS.model) ? DEFAULTS.model
        : ms.filter((m) => size(m) * 2 < (hw.fields.memory_gb.value as number) * 2 ** 30 * 0.8).sort((a, b) => size(b) - size(a))[0]?.id;
      app.cfg.model = fb ?? ms[0].id;
    }
    app.kvIn(S.VLLM_KV, "bf16");
    models = ms;
    app.bar = { fields: ["model", "hw", "kv"], gpus: true, models: ms, kvs: S.VLLM_KV, extra: wd };
  });

  let result = $state.raw<S.ServeResult | null>(null), error = $state<string | null>(null);
  const take = latest();
  $effect(() => {
    if (!models) return;
    take(ask<{ serve: S.ServeResult }>({ serve: S.serveInput(d, cfg) }),
      (x) => { result = x.serve; error = null; if (sel?.startsWith("u") && !x.serve.r.allocation[Number(sel.slice(1))]) sel = null; },
      (e) => { result = null; error = e.message; });
  });

  // "So với máy thật": a pasted vLLM log against the pool estimate; a llama.cpp log belongs to the fit view.
  function analyzeLog(l: RunLog) {
    if (l.runtime !== "vllm") return { rows: [], mismatch: [], other: t("Đây là log của llama.cpp: dán nó ở trang Kiểm tra cấu hình.", "This is a llama.cpp log: paste it on the Check a setup page.") };
    const r = result?.r;
    if (!r) return { rows: [], mismatch: [] };
    const tokens = r.totalBlocks.typical * r.blockSize;
    const info = l.maxLen && l.concurrency != null
      ? t(`vLLM báo đủ chỗ cho ${l.concurrency}× yêu cầu dài ${l.maxLen.toLocaleString("vi")} token; theo dự đoán của FitLens là ${(tokens / l.maxLen).toFixed(2)}×.`,
          `vLLM reports room for ${l.concurrency}× requests of ${l.maxLen.toLocaleString("en")} tokens; the FitLens estimate gives ${(tokens / l.maxLen).toFixed(2)}×.`)
      : undefined;
    const rows = RL.compareVllm(l, { weights: r.weights, kvPool: r.kvPool, totalBlocks: r.totalBlocks, blockSize: r.blockSize, groups: r.groups.length });
    // Weights far off: most often the checkpoint's dtype differs from the "Trọng số" choice; the closest choice is named.
    const w = rows.find((x) => x.key === "weights");
    const mismatch: string[] = [];
    let apply: (() => void) | undefined, applyLabel: string | undefined;
    if (w?.err != null && Math.abs(w.err) > 0.25) {
      const per = r.weights.typical / (S.WEIGHT_DTYPES().find((x) => x.id === wdtype)?.bpw ?? 16);
      const best = S.WEIGHT_DTYPES().map((x) => ({ x, gap: Math.abs(per * x.bpw - w.measured) })).sort((a, b) => a.gap - b.gap)[0]?.x;
      mismatch.push(best && best.id !== wdtype
        ? t(`trọng số đo được gần với ${best.id.toUpperCase()} hơn ${wdtype.toUpperCase()} đang chọn`, `the measured weights are closer to ${best.id.toUpperCase()} than the selected ${wdtype.toUpperCase()}`)
        : t("trọng số lệch nhiều: kiểm tra model và kiểu trọng số đang chọn có đúng checkpoint đang chạy", "the weights are far off: check that the model and weight type match the running checkpoint"));
      if (best && best.id !== wdtype) { apply = () => { wdtype = best.id; }; applyLabel = `${t("Chọn", "Pick")} ${best.id.toUpperCase()}`; }
    }
    return { rows, mismatch, apply, applyLabel, info };
  }

  const onClose = () => { sel = null; };
  $effect(() => {
    const s = result, key = sel;
    if (!s || !key) return;
    const user = key.startsWith("u") ? Number(key.slice(1)) : null;
    const det = user != null ? (s.r.allocation[user] ? S.userDetail(cfg, s, user) : null) : S.serveDetails(d, cfg, s, app.unit)[key as S.PartKey] ?? null;
    if (det) app.inspect({ title: det.title, details: [det], onClose });
  });
  const selUser = $derived(sel?.startsWith("u") ? Number(sel.slice(1)) : null);

  // Block grid on a canvas (pools reach tens of thousands of blocks); colours come from the design tokens.
  let W = $state(0), cv = $state<HTMLCanvasElement>();
  const layout = $derived.by(() => {
    const r = result?.r;
    if (!r || !W) return null;
    const MAXH = 360, n = r.totalBlocks.high + 1; // + null block
    const cell = Math.min(16, Math.max(3, Math.floor(Math.sqrt((W * MAXH) / n))));
    const cols = Math.max(1, Math.floor(W / cell));
    const per = Math.max(1, Math.ceil(n / (cols * Math.floor(MAXH / cell))));
    const cells = Math.ceil(n / per);
    return { cell, cols, per, cells, h: Math.max(cell, Math.ceil(cells / cols) * cell) };
  });
  $effect(() => {
    const r = result?.r, L = layout, c = cv;
    if (!r || !L || !c) return;
    const css = getComputedStyle(document.documentElement), tok = (n: string) => css.getPropertyValue(n).trim();
    const shades = [tok("--data-kv"), tok("--data-kv-2"), tok("--data-kv-3")], dpr = devicePixelRatio || 1;
    c.width = Math.round(W * dpr); c.height = Math.round(L.h * dpr);
    const g = c.getContext("2d")!;
    g.scale(dpr, dpr);
    const gap = L.cell >= 6 ? 2 : 1, used = r.allocation.length * r.blocksPerUser, su = selUser;
    for (let k = 0; k < L.cells; k++) {
      const b = k * L.per - 1, x = (k % L.cols) * L.cell, y = Math.floor(k / L.cols) * L.cell, s = L.cell - gap;
      if (b < 0) { g.fillStyle = tok("--data-overhead"); g.fillRect(x, y, s, s); continue; }
      if (b < used) {
        const u = Math.floor(b / r.blocksPerUser);
        g.fillStyle = shades[u % 3];
        g.globalAlpha = su == null || u === su ? 1 : 0.35;
        g.fillRect(x, y, s, s);
        g.globalAlpha = 1;
      } else if (b < r.totalBlocks.typical) { g.fillStyle = tok("--border-default"); g.fillRect(x, y, s, s); }
      else { g.fillStyle = tok("--data-band"); g.globalAlpha = 0.3; g.fillRect(x, y, s, s); g.globalAlpha = 1; }
    }
  });
  function hit(e: MouseEvent): string | null {
    const r = result?.r, L = layout;
    if (!r || !L || Math.floor(e.offsetX / L.cell) >= L.cols) return null;
    const k = Math.floor(e.offsetY / L.cell) * L.cols + Math.floor(e.offsetX / L.cell);
    if (k >= L.cells) return null;
    const b = k * L.per - 1;
    return b < 0 ? "null" : b < r.allocation.length * r.blocksPerUser ? `u${Math.floor(b / r.blocksPerUser)}` : b < r.totalBlocks.typical ? "free" : "blocks";
  }
  function poolKey(e: KeyboardEvent) {
    const n = result?.r.allocation.length ?? 0;
    if (!n) return;
    const cur = selUser ?? -1;
    const next = e.key === "ArrowRight" ? cur + 1 : e.key === "ArrowLeft" ? cur - 1 : e.key === "Home" ? 0 : e.key === "End" ? n - 1 : null;
    if (next == null) return;
    e.preventDefault();
    sel = `u${Math.min(n - 1, Math.max(0, next))}`;
  }
  const set1 = (v: string, min: number, apply: (n: number) => void) => { if (v !== "" && Number(v) >= min) apply(Math.floor(Number(v))); };
  const SEGS: [string, string, S.PartKey, string][] = [["weights", t("Trọng số", "Weights"), "weights", ""], ["overhead", "Null block", "null", "background:var(--data-overhead)"],
    ["kv", t("KV người dùng", "Users' KV"), "pool", ""], ["free", t("Block trống", "Free blocks"), "free", "background:var(--data-free)"],
    ["band", t("Ngoài gpu_memory_utilization", "Outside gpu_memory_utilization"), "reserve", "background:repeating-linear-gradient(135deg,transparent 0 5px,var(--border-default) 5px 6px)"]];
</script>

{#snippet wd()}
  <div class="field"><div class="field-head"><span class="field-label">{t("Trọng số", "Weights")}</span></div>
    <Segmented items={S.WEIGHT_DTYPES().map((w) => ({ id: w.id, label: w.id.toUpperCase(), title: w.label }))} value={wdtype} onpick={(id) => (wdtype = id)} label={t("Kiểu trọng số", "Weight type")} /></div>
{/snippet}
{#snippet num(label: string, value: string, set: (v: string) => void, step = "1", min = "0", max = "", title = "")}
  <div class="field"><div class="field-head"><span class="field-label">{label}</span></div>
    <input class="input mono" type="number" {value} {step} {min} {max} {title} aria-label={label} onchange={(e) => set(e.currentTarget.value.trim())} /></div>
{/snippet}
{#snippet inputs()}
  {@const u = util ?? S.defaultUtil(d)}
  <section class="card pad-m" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:12px">
    {@render num("gpu_memory_utilization", u == null ? "" : String(u), (v) => { const x = Number(v); util = v === "" ? null : x > 0 && x <= 1 ? x : util; },
      "0.01", "0.05", "1", util == null ? t("mặc định của vLLM (data/runtimes/vllm.json)", "vLLM's default (data/runtimes/vllm.json)") : t("bạn nhập", "entered by you"))}
    {@render num("block_size", String(block), (v) => set1(v, 1, (n) => (block = n)))}
    {@render num(t("Số người", "Users"), String(users), (v) => set1(v, 0, (n) => (users = n)))}
    {@render num(t("Prompt TB (token)", "Avg prompt (tokens)"), String(prompt), (v) => set1(v, 0, (n) => (prompt = n)))}
    {@render num(t("Output TB (token)", "Avg output (tokens)"), String(output), (v) => set1(v, 0, (n) => (output = n)))}
  </section>
{/snippet}

<ViewHead page="serve.html"><CopyLink /></ViewHead>
{#if !models}<div class="skel" style="height:220px"></div><div class="skel" style="height:140px"></div>
{:else if error}{@render inputs()}<Alert msg={/tensor_parallel_size/.test(error)
  ? `${S.errorText(error)}. ${t("Số GPU dùng được", "GPU counts that work")}: ${S.tpChoices(d, cfg.model, MAX_GPUS).join(", ")}.` : S.errorText(error)} />
{:else if !result}<div class="skel" style="height:220px"></div><div class="skel" style="height:140px"></div>
{:else}
  {@const s = result}
  {@const r = s.r}
  {@const u = app.unit}
  {@const cap = r.blocksPerUser ? Math.floor(r.totalBlocks.typical / r.blocksPerUser) : 0}
  {@const served = r.usersServed.typical}
  {@const full = served < users}
  {@const h = d.hardware.find((x) => x.id === cfg.hw)!}
  {@const total = (h.fields.memory_gb.value as number) * 2 ** 30}
  {@const blk = r.bytesPerBlock.typical}
  {@const usedKv = r.allocation.length * r.blocksPerUser * blk}
  {@const sizes = [Math.min(r.weights.typical, r.requestedBytes), r.kvPool.typical > 0 ? blk : 0, usedKv, Math.max(0, r.kvPool.typical - usedKv - blk), total - r.requestedBytes]}
  <ModelWarning model={cfg.model} />
  {@render inputs()}
  <div class="grid-4">
    <StatCard label={cfg.tp! > 1 ? t("Pool KV mỗi GPU", "KV pool per GPU") : t("Pool KV", "KV pool")} ic="database" value={r.kvPool.typical > 0 ? `${num1(r.kvPool.typical, u)} ${u}` : "0"} sub="{S.fmtCount(r.totalBlocks)} block{t('', 's')} × {r.blockSize} {t('token', 'tokens')}" onclick={() => (sel = "pool")} />
    <StatCard label={t("Mỗi người", "Per user")} ic="users" value="{r.blocksPerUser} block{t('', r.blocksPerUser === 1 ? '' : 's')}" sub="{r.tokensPerUser} {t('token', 'tokens')} · {num1(r.blocksPerUser * r.bytesPerBlock.typical * 1000, u)} M{u === 'GB' ? 'B' : 'iB'}" onclick={() => (sel = "served")} />
    <StatCard label={t("Tối đa đồng thời", "Max concurrent")} value={String(cap)} sub={t("người, giá trị điển hình", "users, typical value")} dot="fits" color="fits" onclick={() => (sel = "blocks")} />
    <StatCard label={t("Đang yêu cầu", "Requesting")} value="{served} / {users}" sub={full ? t(`${S.fmtCount(r.usersQueued)} người phải chờ`, `${S.fmtCount(r.usersQueued)} users must wait`) : t("không ai phải chờ", "nobody waits")} dot={full ? "nofit" : "fits"} color={full ? "nofit" : undefined} onclick={() => (sel = full ? "queued" : "served")} />
  </div>
  <section class="card pad" style="gap:16px">
    <div class="row" style="gap:12px;flex-wrap:wrap"><span class="t-h3 grow">{S.summary(d, cfg, s).replace(/ — (dùng dữ liệu|uses ).*/, "")}</span>
      {#if S.isUnverified(d, cfg)}<Badge v="unverified" />{/if}
      {#if r.perUserTps && r.kvPool.typical > 0}<button type="button" class="badge" data-inspect="1" onclick={() => (sel = "tps")}><Icon name="zap" size={12} />{S.fmtTps(r.perUserTps)} {t("mỗi người", "per user")}</button>{/if}
    </div>
    <div style="display:flex;height:40px;border-radius:8px;overflow:hidden;background:var(--bg-hover)" role="img" aria-label="{h.fields.memory_gb.value} GB {t('của', 'on')} {cfg.tp! > 1 ? t('một', 'one') : ''} {shortHw(h)}">
      {#each SEGS as [cls, label, k, st], i (k)}
        <button type="button" class="fb-seg {cls === 'overhead' || cls === 'free' || cls === 'band' ? '' : cls}" data-inspect="1" style="position:relative;width:{Math.max(0, (sizes[i] / total) * 100)}%;height:100%;{st}"
          title="{label}: {num1(sizes[i], u)} {u}" aria-label={label} onclick={() => (sel = k)}></button>
      {/each}
    </div>
    <div class="legend">{#each SEGS as [sw, l, k] (k)}<button type="button" data-inspect="1" onclick={() => (sel = k)}><i class="sw sw-{sw}" aria-hidden="true"></i>{l}</button>{/each}</div>
    {#if cfg.tp! > 1}<p class="t-small c-tertiary" data-tp>{t(`Thanh trên là một trong ${cfg.tp} GPU (tensor parallel): mỗi GPU giữ 1/${cfg.tp} trọng số và ${mla ? "toàn bộ KV MLA (latent không chia)" : "phần KV head của nó"}. Số block, số người và tok/s là của cả server.`,
      `The bar above is one of the ${cfg.tp} GPUs (tensor parallel): each holds 1/${cfg.tp} of the weights and ${mla ? "all of the MLA KV (the latent is not split)" : "its share of the KV heads"}. Blocks, users and tok/s are the whole server's.`)}</p>{/if}
  </section>
  <section class="card pad" style="gap:14px">
    <div class="section-head"><Icon name="grid-3x3" /><h2 class="t-h3">{t(`Pool KV · ${r.totalBlocks.typical} ô`, `KV pool · ${r.totalBlocks.typical} cells`)}</h2>
      {#if selUser != null && r.allocation[selUser]}<Badge v="accent" text="{t('Người', 'User')} {selUser + 1}" />{/if}
      <span class="end">{t("Mỗi ô là một block · bấm để xem một người", "Each cell is a block · click to see one user")}</span></div>
    <div tabindex="0" role="slider" aria-label={t("Chọn người trong pool", "Pick a user in the pool")} aria-valuenow={selUser ?? undefined} style="position:relative;outline-offset:4px" onkeydown={poolKey} bind:clientWidth={W}>
      {#if layout}
        <canvas bind:this={cv} style="width:{W}px;height:{layout.h}px;display:block;cursor:pointer" onclick={(e) => { const k = hit(e); if (k) sel = k; }}
          onmousemove={(e) => { const k = hit(e); e.currentTarget.title = !k ? "" : k.startsWith("u") ? S.userDetail(cfg, s, Number(k.slice(1))).title : k === "null" ? "Null block" : k === "free" ? t("Block trống", "Free block") : t("Chỉ có ở cận trên dải sai số", "Only at the top of the error range"); }}></canvas>
        {#if layout.per > 1}<p class="t-small c-tertiary" style="margin-top:8px">{t(`Pool lớn: mỗi ô = ${layout.per} block.`, `Large pool: each cell = ${layout.per} blocks.`)}</p>{/if}
      {/if}
    </div>
    <p class="t-small c-tertiary">{r.kvPool.typical <= 0 ? t("Không còn bộ nhớ cho pool KV: không ai được phục vụ.", "No memory left for the KV pool: nobody is served.")
      : full ? t(`Hàng chờ: người ${served + 1}–${users} chờ tới khi có người xong và trả block.`, `Queue: users ${served + 1}–${users} wait until someone finishes and returns blocks.`) : t("Không ai phải chờ (điển hình).", "Nobody waits (typical).")}</p>
  </section>
  {@const vkv = ({ bf16: "bfloat16", f16: "float16", fp8: "fp8" } as Record<string, string>)[app.cfg.kv] ?? "auto"}
  <RunCommand tabs={[{ id: "vllm", label: "vLLM", ...R.vllmServe({ model: cfg.model, ctx: Math.max(1, prompt + output), users: Math.max(1, users), kv: vkv, util, block, defaultBlock: VLLM_DEFAULT_BLOCK_SIZE, tp: cfg.tp }), sources: R.SOURCES.vllm }]} />
  <LogCompare expect="vllm" analyze={analyzeLog} />
  <p class="t-small c-tertiary"><Icon name="info" size={14} /> {S.WEIGHT_NOTE()}</p>
  {#if excluded.length}
    <details class="t-small c-tertiary"><summary>{t(`${excluded.length} model không có trong danh sách: engine chưa mô hình hoá pool KV của vLLM cho chúng`, `${excluded.length} models are not in the list: the engine does not model vLLM's KV pool for them yet`)}</summary>
      <ul>{#each excluded as x (x.id)}<li><code>{x.id}</code>: {x.error}</li>{/each}</ul></details>
  {/if}
{/if}
