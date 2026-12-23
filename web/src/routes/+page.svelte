<!-- Landing page (design: Landing · Desktop / Mobile). Every number is the engine's: the live product window, hardware tiles and the receipt
     all run fitMemory on the main thread (one call each) through buildView. The static parts are prerendered. -->
<script lang="ts">
  import { goto } from "$app/navigation";
  import { app } from "#lib/app.svelte.ts";
  import { hwItems, modelItems } from "#lib/items.ts";
  import Icon from "#lib/Icon.svelte";
  import Badge from "#lib/Badge.svelte";
  import VerdictIcon from "#lib/VerdictIcon.svelte";
  import FitBar from "#lib/FitBar.svelte";
  import Picker from "#lib/Picker.svelte";
  import Segmented from "#lib/Segmented.svelte";
  import Thumb from "#lib/Thumb.svelte";
  import { buildView, COMPARE, ctxLabel, DEFAULTS, eachHw, FEATURED, MAX_GPUS, gpusOf, isMix, fmt, GITHUB, HW_TABS, lang, METHOD, num1, PAGES, parseAsk, path, quickFit, rangeGB, shortHw, sourceLabel, t, vcls, type Config } from "#lib/core.ts";
  import { META } from "#lib/meta.ts";
  import LangLinks from "#lib/LangLinks.svelte";

  const TITLE_TEXT = t("FitLens — Model LLM nào chạy vừa GPU của bạn?", "FitLens — Which LLM fits your GPU?");
  const other = lang() === "en" ? "vi" : "en";
  // The live window has its own config: the saved model, hardware and quant, at 32K (it is not saved back).
  let cfg = $state<Config | null>(null);
  $effect.pre(() => { if (app.data && !cfg) cfg = { model: app.cfg.model, hw: app.cfg.hw, quant: app.cfg.quant, kv: "f16", ctx: DEFAULTS.ctx, seq: 1 }; });
  const d = $derived(app.data);
  const QUANTS = $derived(["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "F16"].filter((id) => d?.quants.some((x) => x.id === id)));
  const CTX = [4096, 8192, 32768, 131072];
  const fitHref = (c: Config) => `${path("fit.html")}?${new URLSearchParams({ model: c.model, hw: c.hw, quant: c.quant, ctx: String(c.ctx) })}`;
  const maxOf = (m: string) => d?.models.find((x) => x.id === m)?.fields.max_context?.value as number | undefined;
  $effect.pre(() => { if (cfg) { const max = maxOf(cfg.model); if (max && cfg.ctx > max) cfg.ctx = CTX.filter((n) => n <= max).at(-1) ?? max; } });
  const r = $derived(d && cfg ? quickFit(d, cfg) : null);
  const winUrl = $derived(cfg ? new URL(fitHref(cfg), typeof location === "undefined" ? "https://hostyourllms.tech" : location.href) : null);
  const fit = (over: Partial<Config>) => (d && cfg ? quickFit(d, { ...cfg, ...over })?.verdict ?? null : null);
  const TITLE = { fits: t("Chạy vừa", "Fits"), tight: t("Hơi sát, chưa chắc", "Tight, not sure"), nofit: t("Không chạy vừa", "Does not fit") };
  const TAIL = {
    fits: t("Dù ước lượng lệch về phía xấu, vẫn còn dư chỗ.", "Even if the estimate is off on the bad side, there is room to spare."),
    tight: t("Con số sát dung lượng, nên có thể vừa, có thể không — tuỳ máy thật.", "The number is close to capacity, so it may or may not fit — it depends on the real machine."),
    nofit: t("Dù ước lượng lệch về phía tốt, vẫn thiếu chỗ.", "Even if the estimate is off on the good side, there is not enough room."),
  };

  // Ask bar: parsed on this device, then opened in the right view.
  const TRY = ["Qwen4 35B A3B · RTX 5090", t("RTX 4090 chạy được gì?", "What runs on an RTX 4090?"), "Gemma 4 12B · M4 Max", t("So sánh 3090 với 4090", "Compare 3090 vs 4090")];
  let ask = $state(""), note = $state("");
  function go(text: string) {
    if (!d) return;
    const p = parseAsk(text, d.models, d.hardware, d.quants.map((x) => x.id), FEATURED);
    if (!p.models.length && !p.hw.length && !p.ctx) { note = t("Chưa nhận ra model hay phần cứng nào — thử ghi tên như “Qwen3.6 35B” hoặc “RTX 4090”.", "No model or hardware recognised — try a name such as “Qwen3.6 35B” or “RTX 4090”."); return; }
    const model = p.models[0] ?? app.cfg.model, hw = p.hw[0] ?? app.cfg.hw, quant = p.quant ?? app.cfg.quant;
    const ctx = Math.min(p.ctx ?? app.cfg.ctx, maxOf(model) ?? Infinity);
    const q = new URLSearchParams({ model, hw, quant, ctx: String(ctx) });
    const cards = eachHw(text, d.hardware, FEATURED);
    // "2x3090": a count of identical GPUs, which the fit, find and compare views take (a column each in compare).
    if (COMPARE.test(text) && cards.length > 1) {
      for (const h of cards.slice(0, 3)) q.append("c", [model, h.id, quant, ctx, ...(h.n > 1 ? [h.n] : [])].join(","));
      void goto(`${path("compare.html")}?${q}`);
      return;
    }
    // "3090 + 4090": different cards in one machine; only the multi-GPU view takes a mix (it asks for a model, the current one if none).
    const gs = gpusOf(text, d.hardware, FEATURED, MAX_GPUS);
    if (gs && isMix(gs)) {
      q.set("hw", gs[0]); q.set("gpus", gs.join(","));
      void goto(`${path("gpugrid.html")}?${q}`);
      return;
    }
    // "3090 + 3090" is "2x3090".
    if (gs) q.set("hw", gs[0]);
    const n = gs?.length ?? p.gpus;
    if (n && n > 1) q.set("ngpu", String(n));
    if (p.hw.length && !p.models.length) { q.delete("model"); q.delete("quant"); q.set("ctx", String(p.ctx ?? app.cfg.ctx)); void goto(`${path("find.html")}?${q}`); }
    else void goto(`${path("fit.html")}?${q}`);
  }

  const ORDER = ["fit.html", "find.html", "curve.html", "layers.html", "gpugrid.html", "matrix.html", "serve.html", "roofline.html", "compare.html"];
  const ABOUT: Record<string, string> = {
    "fit.html": t("VRAM chia thế nào giữa trọng số, KV cache và trạng thái, và có vừa không.", "How VRAM splits between weights, KV cache and state, and whether it fits."),
    "find.html": t("Chọn phần cứng, thấy mọi model chạy vừa kèm quant, context và tốc độ.", "Pick hardware, see every model that fits with its quant, context and speed."),
    "curve.html": t("Context dài nhất chạy được trước khi hết bộ nhớ.", "The longest context that runs before memory runs out."),
    "layers.html": t("Từng layer giữ bao nhiêu KV cache hoặc trạng thái.", "How much KV cache or state each layer holds."),
    "gpugrid.html": t("Chia model qua nhiều GPU hoặc offload sang RAM.", "Split a model across GPUs or offload to RAM."),
    "matrix.html": t("So các mức quant trên cùng một phần cứng.", "Compare quants on the same hardware."),
    "serve.html": t("Số người dùng phục vụ đồng thời với vLLM.", "How many users vLLM serves at once."),
    "roofline.html": t("Tốc độ decode ước lượng và nút thắt.", "Estimated decode speed and the bottleneck."),
    "compare.html": t("Đặt nhiều cấu hình cạnh nhau.", "Put several setups side by side."),
  };
  const SPAN: Record<string, number> = { "fit.html": 2, "find.html": 2, "roofline.html": 2 };
  const href = (p: string) => (d ? app.hrefFor(p) : path(p));
  const VENDOR: Record<string, string> = { nvidia: "NVIDIA", amd: "AMD", apple: "Apple Silicon", intel: "Intel" };
  // Hardware tiles and the receipt: the window's model · quant at 32K, as first drawn.
  const tileCfg = $derived(cfg ? { ...cfg, ctx: DEFAULTS.ctx } : null);
  let tile0 = $state<Config | null>(null);
  $effect.pre(() => { if (tileCfg && !tile0) tile0 = tileCfg; });
  const name = $derived(tile0 ? tile0.model.split("/").pop()! : "");
  const receipt = $derived.by(() => {
    if (!d || !tile0) return null;
    const x = quickFit(d, tile0);
    return x ? { r: x, det: buildView(d, tile0, x, "GB").details.kv } : null;
  });
</script>

<svelte:head>
  <title>{TITLE_TEXT}</title>
  <meta name="description" content={META()["index.html"]} />
  <LangLinks page="index.html" />
  <meta property="og:type" content="website" /><meta property="og:title" content={TITLE_TEXT} /><meta property="og:image" content="https://hostyourllms.tech/og.png" /><meta name="twitter:card" content="summary_large_image" />
</svelte:head>

<header class="lp-nav">
  <div class="lp-in row">
    <a class="logo" href={path("index.html")} aria-label={t("FitLens, về trang chủ", "FitLens home")}><span class="logo-mark" aria-hidden="true"><i></i><i></i><i></i></span><span>FitLens</span></a>
    <nav class="lp-links" aria-label={t("Trang", "Pages")}>
      <a href="#tool">{t("Công cụ", "Tool")}</a><a href="#views">{t("9 góc nhìn", "9 views")}</a><a href={METHOD}>{t("Phương pháp", "Method")}</a><a href="#hardware">{t("Dữ liệu", "Data")}</a><a href={lang() === "en" ? "/en/vram/" : "/vram/"} data-sveltekit-reload>{t("Bảng tra VRAM", "VRAM table")}</a><a href={path("index.html", other)} hreflang={other} lang={other} data-sveltekit-reload>{other === "en" ? "English" : "Tiếng Việt"}</a>
    </nav>
    <span class="grow"></span>
    <a class="btn ghost" id="nav-gh" href={GITHUB} target="_blank" rel="noopener">GitHub <Icon name="arrow-up-right" /></a>
    <a class="btn primary" href={href("fit.html")}>{t("Mở công cụ", "Open the tool")} <Icon name="arrow-right" /></a>
  </div>
</header>

<main>
  <section class="lp-hero">
    <a class="lp-pill" href="#views"><span class="badge accent">{t("Mới", "New")}</span><span id="news">{t("Đã có hồ sơ Qwen 4, Gemma 4, DeepSeek V4", "Qwen 4, Gemma 4 and DeepSeek V4 profiles are in")}</span><Icon name="arrow-right" /></a>
    <h1 class="lp-h1"><span>{t("Model LLM nào chạy vừa", "Which LLM fits")}</span> <span class="c-secondary">{t("GPU của bạn?", "your GPU?")}</span></h1>
    <p class="lp-lead">{t("Chọn model và card đồ hoạ của bạn, xem ngay có chạy vừa không và VRAM đi đâu hết. Đổi context, quant hay số người dùng để xem kết quả thay đổi thế nào. Con số nào cũng có nguồn và mức sai lệch đi kèm.", "Pick a model and your graphics card, and see right away whether it fits and where the VRAM goes. Change the context, quant or number of users to see how the result moves. Every number comes with its source and its error range.")}</p>
    <form class="lp-ask" role="search" onsubmit={(e) => { e.preventDefault(); go(ask); }}>
      <Icon name="sparkles" cls="c-accent" />
      <input id="ask-in" type="text" autocomplete="off" placeholder={t("Gemma 4 31B trên RTX 4090, context 32K", "Gemma 4 31B on RTX 4090, context 32K")} aria-label={t("Hỏi bằng một câu: model, phần cứng, context", "Ask in one sentence: model, hardware, context")} bind:value={ask} />
      <button class="btn primary l" type="submit">{t("Kiểm tra", "Check")} <Icon name="arrow-right" /></button>
    </form>
    <p class="lp-ask-note" role="status">{note}</p>
    <div class="lp-try"><span class="t-small c-tertiary">{t("Thử:", "Try:")}</span>
      {#if d}{#each TRY as x (x)}<button type="button" class="chip" onclick={() => { ask = x; go(x); }}>{x}</button>{/each}{/if}</div>
  </section>

  <section class="lp-window" id="tool" aria-label={t("Kiểm tra cấu hình, trực tiếp", "Check a setup, live")}>
    <div class="lp-window-head">
      <span class="row" style="gap:8px"><Icon name="gauge" cls="c-tertiary" /><span class="t-small" style="font-weight:500">{t("Kiểm tra cấu hình", "Check a setup")}</span><span class="t-small c-tertiary">· {t("trực tiếp", "live")}</span></span>
      <!-- The address bar shows host + page only; the copy button and the tooltip keep the full link. -->
      <span class="row lp-url" style="gap:8px"><span class="t-mono-s c-tertiary" title={winUrl?.href}>{winUrl ? `${winUrl.host}${winUrl.pathname}` : ""}</span>
        <button class="btn ghost s icon" type="button" title={t("Sao chép liên kết", "Copy link")} aria-label={t("Sao chép liên kết", "Copy link")} onclick={() => winUrl && navigator.clipboard?.writeText(winUrl.href)}><Icon name="copy" /></button></span>
    </div>
    <div class="lp-window-body">
      <div class="lp-controls">
        {#if d && cfg}
          {@const max = maxOf(cfg.model)}
          <Picker label="Model" items={modelItems(d.models, (id) => fit({ model: id }))} value={cfg.model} mono placeholder={t("Tìm model…", "Search models…")} onpick={(id) => (cfg!.model = id)} />
          <Picker label={t("Phần cứng", "Hardware")} items={hwItems(d, (id) => fit({ hw: id }))} value={cfg.hw} tabs={HW_TABS()} placeholder={t("Tìm GPU, chip…", "Search GPUs, chips…")} onpick={(id) => (cfg!.hw = id)} />
          <div class="field"><span class="field-label">{t("Quant trọng số", "Weight quant")}</span><Segmented items={QUANTS.map((id) => ({ id, label: id }))} value={cfg.quant} onpick={(id) => (cfg!.quant = id)} label={t("Quant trọng số", "Weight quant")} /></div>
          <div class="field"><span class="field-label">Context</span>
            <div class="row" style="gap:8px;flex-wrap:wrap" role="radiogroup" aria-label="Context">
              {#each CTX.filter((n) => !max || n <= max) as n (n)}<button type="button" class="chip" role="radio" aria-checked={n === cfg.ctx} onclick={() => (cfg!.ctx = n)}>{ctxLabel(n)}</button>{/each}
            </div></div>
        {:else}<div class="skel" style="height:280px"></div>{/if}
      </div>
      <div class="lp-result">
        {#if app.error}<div class="alert error" role="alert"><Icon name="triangle-alert" />{t("Không tải được dữ liệu", "Could not load the data")}: {app.error}</div>
        {:else if !d || !cfg}<div class="skel" style="height:220px"></div>
        {:else if !r}<div class="alert error"><Icon name="triangle-alert" />{t("Không tính được cấu hình này.", "Cannot compute this setup.")}</div>
        {:else}
          {@const v = buildView(d, cfg, r, "GB")}
          {@const h = d.hardware.find((x) => x.id === cfg!.hw)!}
          {@const k = vcls(r.verdict)}
          {@const free = r.capacityBytes - r.used.typical}
          <div class="verdict-row"><VerdictIcon v={r.verdict} large /><div class="grow"><div class="verdict-title {k}">{TITLE[k]}</div>
            <p class="verdict-text">{t("Cần", "Needs")} <b>{fmt(r.used.typical, "GB")}</b> ({t("dải", "range")} {rangeGB(r.used, "GB")}) {t("trên", "of")} <b>{fmt(r.capacityBytes, "GB")}</b> {t("của", "on")} {shortHw(h)}. {TAIL[k]}</p></div></div>
          <FitBar segments={v.segments.filter((s) => s.part !== "free")} capacity={r.capacityBytes} band={r.used} unit="GB" capLabel="{t('Dung lượng', 'Capacity')} {num1(r.capacityBytes, 'GB')} GB" style="margin-top:24px" />
          <div class="legend" style="margin-top:12px">
            <span class="row" style="gap:8px"><i class="sw sw-weights" aria-hidden="true"></i>{t("Trọng số", "Weights")}<b>{fmt(r.weights.typical, "GB")}</b><span class="rng">{num1(r.weights.low, "GB")}–{num1(r.weights.high, "GB")}</span></span>
            <span class="row" style="gap:8px"><i class="sw sw-kv" aria-hidden="true"></i>KV cache<b>{fmt(r.kv.typical, "GB")}</b><span class="rng">{num1(r.kv.low, "GB")}–{num1(r.kv.high, "GB")}</span></span>
            <span class="row" style="gap:8px"><i class="sw sw-free" aria-hidden="true"></i>{free >= 0 ? t("Còn trống", "Free") : t("Thiếu", "Short")}<b>{fmt(Math.abs(free), "GB")}</b></span>
            <a class="end" href={fitHref(cfg)}>{t("Mở trong công cụ", "Open in the tool")} <Icon name="arrow-right" size={14} /></a>
          </div>
        {/if}
      </div>
    </div>
  </section>

  <section class="lp-stats lp-in" aria-label={t("Số liệu", "Figures")}>
    {#if d}
      {@const rel = d.relErr.value}
      {#each [[String(d.models.length), t("model có hồ sơ, mỗi trường kèm nguồn", "model profiles, every field with its source")], [String(d.hardware.length), t("phần cứng: GPU rời, Apple Silicon, card trung tâm dữ liệu", "hardware: discrete GPUs, Apple Silicon, data-center cards")],
        [`±${Math.round((typeof rel === "number" ? rel : rel.weights) * 100)}%`, t("sai số trọng số, phân vị 90 so với ca kiểm thử thật", "weight error, 90th percentile against real test cases")], [String(ORDER.length), t("góc nhìn cho cùng một cấu hình — đổi view không mất lựa chọn", "views of the same setup — switching views keeps your choices")]] as [n, l] (l)}
        <div class="lp-stat"><span class="lp-stat-n">{n}</span><span class="t-small c-secondary">{l}</span></div>
      {/each}
    {/if}
  </section>

  <section class="lp-section lp-in" id="views">
    <p class="t-overline c-accent">{t("Một cấu hình · chín góc nhìn", "One setup · nine views")}</p>
    <h2 class="lp-h2">{t("Chín câu hỏi về cùng một cấu hình", "Nine questions about one setup")}</h2>
    <p class="lp-sub">{t("Bạn chọn cấu hình một lần, rồi sang trang nào cũng được giữ nguyên — so sánh, chia GPU hay ước tốc độ mà không phải nhập lại.", "Pick a setup once and every page keeps it — compare, split across GPUs or estimate speed without entering it again.")}</p>
    <div class="lp-bento">
      {#if d}
        {#each ORDER as f (f)}
          <a class="card lp-q" class:wide={SPAN[f]} href={href(f)}>
            <div class="lp-thumb" aria-hidden="true"><Thumb kind={f} w={SPAN[f] ? 480 : 220} h={86} /></div>
            <div class="row" style="gap:8px;align-items:flex-start"><span class="t-h4 grow">{PAGES().find((x) => x[0] === f)?.[1]}</span><Icon name="arrow-up-right" /></div>
            <span class="t-small c-secondary">{ABOUT[f]}</span>
          </a>
        {/each}
      {/if}
    </div>
  </section>

  <section class="lp-in" id="game">
    <a class="lp-game" href={href("game.html")}>
      <span class="lp-game-text"><span class="t-overline c-accent">{t("Trò chơi mỗi ngày", "Daily game")}</span>
        <span class="lp-game-h">{t("Vừa khít: đoán VRAM, đừng để tràn", "Snug Fit: guess the VRAM, don't overflow")}</span>
        <span class="c-secondary">{t("Năm card, mỗi card nạp model cho đầy nhất có thể. Ai cũng chơi cùng một bộ bài trong ngày.", "Five cards, each to be filled with models as far as you dare. Everyone gets the same deal each day.")}</span>
        <span class="btn">{t("Chơi ván hôm nay", "Play today's deal")}<Icon name="arrow-right" /></span></span>
      <span class="gpu-tank" aria-hidden="true"><span class="gpu-track"><i style="width:30%"></i><i class="kv" style="width:9%"></i><i style="width:17%"></i><i class="kv" style="width:26%"></i><i style="width:8%"></i><i class="kv" style="width:3%"></i><em style="left:95%"></em></span></span>
    </a>
  </section>

  <section class="lp-section lp-in" id="hardware">
    <div class="lp-head-row">
      <div>
        <p class="t-overline c-accent">{t("Phần cứng phổ biến", "Popular hardware")}</p>
        <h2 class="lp-h2">{t("Thử nhanh với phần cứng phổ biến", "Try it on popular hardware")}</h2>
        <p class="lp-sub">{tile0 ? t(`Kết luận tính cho ${name} · ${tile0.quant} · ${ctxLabel(tile0.ctx)}. Bấm một thẻ để thử trong công cụ.`, `Verdicts for ${name} · ${tile0.quant} · ${ctxLabel(tile0.ctx)}. Click a card to try it in the tool.`) : t("Bấm một thẻ để thử trong công cụ.", "Click a card to try it in the tool.")}</p>
      </div>
      <a class="btn" href={tile0 ? fitHref(tile0) : path("fit.html")}>{d ? t(`Xem cả ${d.hardware.length} phần cứng `, `See all ${d.hardware.length} hardware `) : t("Xem cả phần cứng ", "See all hardware ")}<Icon name="arrow-right" /></a>
    </div>
    <div class="lp-tiles">
      {#if d && tile0}
        {#each FEATURED.map((id) => d.hardware.find((x) => x.id === id)).filter((x) => !!x) as h (h.id)}
          {@const tf = quickFit(d, { ...tile0, hw: h.id })}
          {@const gb = h.fields.memory_gb.value as number}
          {@const frac = h.fields.gpu_memory_fraction_default?.value as number | undefined}
          {@const pct = tf ? Math.round((tf.used.typical / tf.capacityBytes) * 100) : null}
          <a class="card lp-tile" class:sel={h.id === tile0.hw} href={fitHref({ ...tile0, hw: h.id })}>
            <div class="row" style="justify-content:space-between;gap:8px"><span class="t-overline c-tertiary">{VENDOR[h.vendor ?? ""] ?? h.vendor ?? ""}</span>{#if tf}<Badge v={tf.verdict} />{/if}</div>
            <span class="t-h4">{shortHw(h)}</span>
            <div class="row" style="gap:6px;align-items:baseline"><span class="lp-gb">{gb}</span><span class="t-small c-tertiary">{frac ? t(`GB · GPU dùng ${Math.round(gb * frac)} GB`, `GB · GPU uses ${Math.round(gb * frac)} GB`) : "GB"}</span></div>
            <div class="lp-meter"><i style="width:{Math.min(100, pct ?? 0)}%;background:var(--status-{tf ? vcls(tf.verdict) : 'tight'})"></i></div>
            <div class="row t-mono-s c-tertiary" style="justify-content:space-between"><span>{pct == null ? "—" : t(`model dùng ${pct}%`, `model uses ${pct}%`)}</span><span>{h.fields.memory_bandwidth_gbs?.value ?? "—"} GB/s</span></div>
          </a>
        {/each}
      {/if}
    </div>
  </section>

  <section class="lp-section lp-in lp-trust" id="receipts">
    <div>
      <p class="t-overline c-accent">{t("Rõ ràng, kiểm chứng được", "Clear and checkable")}</p>
      <h2 class="lp-h2">{t("Bấm vào bất kỳ con số nào để xem nó được tính ra sao", "Click any number to see how it was worked out")}</h2>
      <ul class="lp-bullets">
        <li><span class="picker-logo"><Icon name="file-code" /></span><div><b>{t("Dữ liệu nào cũng có nguồn", "Every piece of data has a source")}</b><p>{t("Kích thước model lấy từ file config.json của từng bản phát hành; thông số card lấy từ trang của hãng.", "Model sizes come from each release's config.json; card specs come from the maker's pages.")}</p></div></li>
        <li><span class="picker-logo"><Icon name="ruler" /></span><div><b>{t("Mỗi con số là một khoảng, không phải một điểm", "Every number is a range, not a point")}</b><p>{t("Khoảng thấp–cao dựa trên sai lệch thật khi so với máy chạy thật (90% trường hợp nằm trong khoảng này), không phải đoán.", "The low–high range comes from the real error against real machines (90% of cases fall inside it), not a guess.")}</p></div></li>
        <li><span class="picker-logo"><Icon name="book-open" /></span><div><b>{t("Mã nguồn và dữ liệu mở", "Open code and data")}</b><p>{t("Công thức, dữ liệu và các ca kiểm thử đều công khai trên GitHub — thấy sai là góp ý hoặc sửa được ngay.", "The formulas, data and test cases are all public on GitHub — spot a mistake and you can report or fix it right away.")}</p></div></li>
      </ul>
    </div>
    <div class="card lp-receipt">
      {#if receipt}
        {@const { r: x, det } = receipt}
        <div class="row" style="gap:8px"><i class="sw sw-kv" aria-hidden="true"></i><span class="t-small grow" style="font-weight:500">KV cache · {name}</span><span class="t-mono">{fmt(x.kv.typical, "GB")}</span></div>
        <div class="code">{#each det.formula.split("; ") as l, i (i)}<span class:k={!i}>{l}</span>{/each}<span>= <b class="k">{fmt(x.kv.typical, "GB")}</b>{rangeGB(x.kv, "GB").includes("–") ? ` (${rangeGB(x.kv, "GB")})` : ""}</span></div>
        <div class="kv-table">{#each det.inputs.slice(0, 5) as i, k (k)}<div class="kv-row"><span class="n">{i.name}</span><span class="v">{i.value}</span><span class="s c-accent">{sourceLabel(i)}</span></div>{/each}</div>
      {:else}<div class="skel" style="height:260px"></div>{/if}
    </div>
  </section>

  <section class="lp-in">
    <div class="lp-closer">
      <div>
        <h2 class="lp-h2" style="max-width:620px">{t("Biết mình cần bao nhiêu VRAM trước khi mua hay thuê card.", "Know how much VRAM you need before you buy or rent a card.")}</h2>
        <p class="lp-sub">{t("Miễn phí · không cần đăng nhập · tính ngay trên máy bạn, không gửi gì đi.", "Free · no sign-in · computed on your device, nothing is sent.")}</p>
      </div>
      <div class="lp-closer-cta">
        <a class="btn primary l" href={href("fit.html")}>{t("Kiểm tra cấu hình", "Check a setup")} <Icon name="arrow-right" /></a>
        <a class="btn l" href={GITHUB} target="_blank" rel="noopener">{t("Mã nguồn và dữ liệu", "Code and data")} <Icon name="arrow-up-right" /></a>
      </div>
    </div>
  </section>
</main>

<footer class="lp-foot lp-in">
  <div class="lp-foot-top">
    <div style="max-width:320px"><a class="logo" href={path("index.html")}><span class="logo-mark" aria-hidden="true"><i></i><i></i><i></i></span><span>FitLens</span></a>
      <p class="t-small c-tertiary" style="margin-top:12px">{t("Model LLM nào chạy vừa GPU của bạn? Ước lượng bộ nhớ và tốc độ, có nguồn và dải sai số.", "Which LLM fits your GPU? Memory and speed estimates, with sources and error ranges.")}</p></div>
    <div class="lp-foot-cols">
      {#if d}
        {#each [[t("Công cụ", "Tool"), [[t("Kiểm tra cấu hình", "Check a setup"), href("fit.html")], [t("Context tối đa", "Max context"), href("curve.html")], [t("Chọn quant", "Pick a quant"), href("matrix.html")], [t("So sánh", "Compare"), href("compare.html")], [t("Trò chơi", "Game"), href("game.html")]]],
          [t("Dữ liệu", "Data"), [[`${d.models.length} model${t("", "s")}`, `${GITHUB}/tree/main/data/models`], [`${d.hardware.length} ${t("phần cứng", "hardware")}`, `${GITHUB}/tree/main/data/hardware`], [t("Mức quant", "Quants"), `${GITHUB}/tree/main/data/quant`], [t("Phương pháp", "Method"), METHOD]]],
          [t("Dự án", "Project"), [["GitHub", GITHUB], [t("Báo lỗi dữ liệu", "Report a data error"), `${GITHUB}/issues`]]]] as [hd, links] (hd)}
          <div class="lp-foot-col"><span class="t-small" style="font-weight:500">{hd}</span>
            {#each links as [l, u] (l)}<a href={u} target={u.startsWith("http") ? "_blank" : undefined} rel={u.startsWith("http") ? "noopener" : undefined}>{l}</a>{/each}</div>
        {/each}
      {/if}
    </div>
  </div>
  <div class="lp-foot-bottom"><span class="t-caption c-tertiary">© 2026 FitLens · {t("Mã nguồn mở", "Open source")}</span></div>
</footer>
