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
  import { buildView, ctxLabel, DEFAULTS, eachHw, FEATURED, fmt, GITHUB, HW_TABS, METHOD, num1, PAGES, parseAsk, quickFit, rangeGB, shortHw, sourceLabel, vcls, type Config } from "#lib/core.ts";
  import { META } from "#lib/meta.ts";

  const TITLE_TEXT = "FitLens — Model LLM nào chạy vừa GPU của bạn?";
  // The live window has its own config: the saved model, hardware and quant, at 32K (it is not saved back).
  let cfg = $state<Config | null>(null);
  $effect.pre(() => { if (app.data && !cfg) cfg = { model: app.cfg.model, hw: app.cfg.hw, quant: app.cfg.quant, kv: "f16", ctx: DEFAULTS.ctx, seq: 1 }; });
  const d = $derived(app.data);
  const QUANTS = $derived(["Q4_K_M", "Q5_K_M", "Q6_K", "Q8_0", "F16"].filter((id) => d?.quants.some((x) => x.id === id)));
  const CTX = [4096, 8192, 32768, 131072];
  const fitHref = (c: Config) => `/fit.html?${new URLSearchParams({ model: c.model, hw: c.hw, quant: c.quant, ctx: String(c.ctx) })}`;
  const maxOf = (m: string) => d?.models.find((x) => x.id === m)?.fields.max_context?.value as number | undefined;
  $effect.pre(() => { if (cfg) { const max = maxOf(cfg.model); if (max && cfg.ctx > max) cfg.ctx = CTX.filter((n) => n <= max).at(-1) ?? max; } });
  const r = $derived(d && cfg ? quickFit(d, cfg) : null);
  const winUrl = $derived(cfg ? new URL(fitHref(cfg), typeof location === "undefined" ? "https://hostyourllms.tech" : location.href) : null);
  const fit = (over: Partial<Config>) => (d && cfg ? quickFit(d, { ...cfg, ...over })?.verdict ?? null : null);
  const TITLE = { fits: "Chạy vừa", tight: "Hơi sát, chưa chắc", nofit: "Không chạy vừa" };
  const TAIL = { fits: "Dù ước lượng lệch về phía xấu, vẫn còn dư chỗ.", tight: "Con số sát dung lượng, nên có thể vừa, có thể không — tuỳ máy thật.", nofit: "Dù ước lượng lệch về phía tốt, vẫn thiếu chỗ." };

  // Ask bar: parsed on this device, then opened in the right view.
  const TRY = ["Qwen4 35B A3B · RTX 5090", "DeepSeek V4 Flash · H100", "Gemma 4 12B · M4 Max", "So sánh 3090 với 4090"];
  let ask = $state(""), note = $state("");
  function go(text: string) {
    if (!d) return;
    const p = parseAsk(text, d.models, d.hardware, d.quants.map((x) => x.id), FEATURED);
    if (!p.models.length && !p.hw.length && !p.ctx) { note = "Chưa nhận ra model hay phần cứng nào — thử ghi tên như “Qwen3.6 35B” hoặc “RTX 4090”."; return; }
    const model = p.models[0] ?? app.cfg.model, hw = p.hw[0] ?? app.cfg.hw, quant = p.quant ?? app.cfg.quant;
    const ctx = Math.min(p.ctx ?? app.cfg.ctx, maxOf(model) ?? Infinity);
    const q = new URLSearchParams({ model, hw, quant, ctx: String(ctx) });
    const cards = eachHw(text, d.hardware, FEATURED);
    if (/so sánh|so sanh|compare|\bvs\b/i.test(text) && cards.length > 1) {
      for (const h of cards.slice(0, 3)) q.append("c", [model, h, quant, ctx].join(","));
      void goto(`/compare.html?${q}`);
    } else if (p.gpus && p.gpus > 1) { q.set("gpus", Array(p.gpus).fill(hw).join(",")); void goto(`/gpugrid.html?${q}`); }
    else void goto(`/fit.html?${q}`);
  }

  const ORDER = ["fit.html", "curve.html", "layers.html", "gpugrid.html", "matrix.html", "serve.html", "roofline.html", "compare.html"];
  const ABOUT: Record<string, string> = {
    "fit.html": "VRAM chia thế nào giữa trọng số, KV cache và trạng thái, và có vừa không.", "curve.html": "Context dài nhất chạy được trước khi hết bộ nhớ.",
    "layers.html": "Từng layer giữ bao nhiêu KV cache hoặc trạng thái.", "gpugrid.html": "Chia model qua nhiều GPU hoặc offload sang RAM.",
    "matrix.html": "So các mức quant trên cùng một phần cứng.", "serve.html": "Số người dùng phục vụ đồng thời với vLLM.",
    "roofline.html": "Tốc độ decode ước lượng và nút thắt.", "compare.html": "Đặt nhiều cấu hình cạnh nhau.",
  };
  const SPAN: Record<string, number> = { "fit.html": 2, "matrix.html": 2, "roofline.html": 2, "compare.html": 2 };
  const href = (p: string) => (d ? app.hrefFor(p) : `/${p}`);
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
  <meta name="description" content={META["index.html"]} />
  <meta property="og:type" content="website" /><meta property="og:title" content={TITLE_TEXT} /><meta property="og:image" content="https://hostyourllms.tech/og.png" /><meta name="twitter:card" content="summary_large_image" />
</svelte:head>

<header class="lp-nav">
  <div class="lp-in row">
    <a class="logo" href="/" aria-label="FitLens, về trang chủ"><span class="logo-mark" aria-hidden="true"><i></i><i></i><i></i></span><span>FitLens</span></a>
    <nav class="lp-links" aria-label="Trang">
      <a href="#tool">Công cụ</a><a href="#views">8 góc nhìn</a><a href={METHOD}>Phương pháp</a><a href="#hardware">Dữ liệu</a><a href="/vram/" data-sveltekit-reload>Bảng tra VRAM</a><a href="/en/vram/" hreflang="en" lang="en" data-sveltekit-reload>English</a>
    </nav>
    <span class="grow"></span>
    <a class="btn ghost" id="nav-gh" href={GITHUB} target="_blank" rel="noopener">GitHub <Icon name="arrow-up-right" /></a>
    <a class="btn primary" href={href("fit.html")}>Mở công cụ <Icon name="arrow-right" /></a>
  </div>
</header>

<main>
  <section class="lp-hero">
    <a class="lp-pill" href="#views"><span class="badge accent">Mới</span><span id="news">Đã có hồ sơ Qwen 4, Gemma 4, DeepSeek V4</span><Icon name="arrow-right" /></a>
    <h1 class="lp-h1"><span>Model LLM nào chạy vừa</span> <span class="c-secondary">GPU của bạn?</span></h1>
    <p class="lp-lead">Chọn model và card đồ hoạ của bạn, xem ngay có chạy vừa không và VRAM đi đâu hết. Đổi context, quant hay số người dùng để xem kết quả thay đổi thế nào. Con số nào cũng có nguồn và mức sai lệch đi kèm.</p>
    <form class="lp-ask" role="search" onsubmit={(e) => { e.preventDefault(); go(ask); }}>
      <Icon name="sparkles" cls="c-accent" />
      <input id="ask-in" type="text" autocomplete="off" placeholder="Gemma 4 31B trên RTX 4090, context 32K" aria-label="Hỏi bằng một câu: model, phần cứng, context" bind:value={ask} />
      <button class="btn primary l" type="submit">Kiểm tra <Icon name="arrow-right" /></button>
    </form>
    <p class="lp-ask-note" role="status">{note}</p>
    <div class="lp-try"><span class="t-small c-tertiary">Thử:</span>
      {#if d}{#each TRY as t (t)}<button type="button" class="chip" onclick={() => { ask = t; go(t); }}>{t}</button>{/each}{/if}</div>
  </section>

  <section class="lp-window" id="tool" aria-label="Kiểm tra cấu hình, trực tiếp">
    <div class="lp-window-head">
      <span class="row" style="gap:8px"><Icon name="gauge" cls="c-tertiary" /><span class="t-small" style="font-weight:500">Kiểm tra cấu hình</span><span class="t-small c-tertiary">· trực tiếp</span></span>
      <!-- The address bar shows host + page only; the copy button and the tooltip keep the full link. -->
      <span class="row lp-url" style="gap:8px"><span class="t-mono-s c-tertiary" title={winUrl?.href}>{winUrl ? `${winUrl.host}${winUrl.pathname}` : ""}</span>
        <button class="btn ghost s icon" type="button" title="Sao chép liên kết" aria-label="Sao chép liên kết" onclick={() => winUrl && navigator.clipboard?.writeText(winUrl.href)}><Icon name="copy" /></button></span>
    </div>
    <div class="lp-window-body">
      <div class="lp-controls">
        {#if d && cfg}
          {@const max = maxOf(cfg.model)}
          <Picker label="Model" items={modelItems(d.models, (id) => fit({ model: id }))} value={cfg.model} mono placeholder="Tìm model…" onpick={(id) => (cfg!.model = id)} />
          <Picker label="Phần cứng" items={hwItems(d, (id) => fit({ hw: id }))} value={cfg.hw} tabs={HW_TABS} placeholder="Tìm GPU, chip…" onpick={(id) => (cfg!.hw = id)} />
          <div class="field"><span class="field-label">Quant trọng số</span><Segmented items={QUANTS.map((id) => ({ id, label: id }))} value={cfg.quant} onpick={(id) => (cfg!.quant = id)} label="Quant trọng số" /></div>
          <div class="field"><span class="field-label">Context</span>
            <div class="row" style="gap:8px;flex-wrap:wrap" role="radiogroup" aria-label="Context">
              {#each CTX.filter((n) => !max || n <= max) as n (n)}<button type="button" class="chip" role="radio" aria-checked={n === cfg.ctx} onclick={() => (cfg!.ctx = n)}>{ctxLabel(n)}</button>{/each}
            </div></div>
        {:else}<div class="skel" style="height:280px"></div>{/if}
      </div>
      <div class="lp-result">
        {#if app.error}<div class="alert error" role="alert"><Icon name="triangle-alert" />Không tải được dữ liệu: {app.error}</div>
        {:else if !d || !cfg}<div class="skel" style="height:220px"></div>
        {:else if !r}<div class="alert error"><Icon name="triangle-alert" />Không tính được cấu hình này.</div>
        {:else}
          {@const v = buildView(d, cfg, r, "GB")}
          {@const h = d.hardware.find((x) => x.id === cfg!.hw)!}
          {@const k = vcls(r.verdict)}
          {@const free = r.capacityBytes - r.used.typical}
          <div class="verdict-row"><VerdictIcon v={r.verdict} large /><div class="grow"><div class="verdict-title {k}">{TITLE[k]}</div>
            <p class="verdict-text">Cần <b>{fmt(r.used.typical, "GB")}</b> (dải {rangeGB(r.used, "GB")}) trên <b>{fmt(r.capacityBytes, "GB")}</b> của {shortHw(h)}. {TAIL[k]}</p></div></div>
          <FitBar segments={v.segments.filter((s) => s.part !== "free")} capacity={r.capacityBytes} band={r.used} unit="GB" capLabel="Dung lượng {num1(r.capacityBytes, 'GB')} GB" style="margin-top:24px" />
          <div class="legend" style="margin-top:12px">
            <span class="row" style="gap:8px"><i class="sw sw-weights" aria-hidden="true"></i>Trọng số<b>{fmt(r.weights.typical, "GB")}</b><span class="rng">{num1(r.weights.low, "GB")}–{num1(r.weights.high, "GB")}</span></span>
            <span class="row" style="gap:8px"><i class="sw sw-kv" aria-hidden="true"></i>KV cache<b>{fmt(r.kv.typical, "GB")}</b><span class="rng">{num1(r.kv.low, "GB")}–{num1(r.kv.high, "GB")}</span></span>
            <span class="row" style="gap:8px"><i class="sw sw-free" aria-hidden="true"></i>{free >= 0 ? "Còn trống" : "Thiếu"}<b>{fmt(Math.abs(free), "GB")}</b></span>
            <a class="end" href={fitHref(cfg)}>Mở trong công cụ <Icon name="arrow-right" size={14} /></a>
          </div>
        {/if}
      </div>
    </div>
  </section>

  <section class="lp-stats lp-in" aria-label="Số liệu">
    {#if d}
      {@const rel = d.relErr.value}
      {#each [[String(d.models.length), "model có hồ sơ, mỗi trường kèm nguồn"], [String(d.hardware.length), "phần cứng: GPU rời, Apple Silicon, card trung tâm dữ liệu"],
        [`±${Math.round((typeof rel === "number" ? rel : rel.weights) * 100)}%`, "sai số trọng số, phân vị 90 so với ca kiểm thử thật"], [String(ORDER.length), "góc nhìn cho cùng một cấu hình — đổi view không mất lựa chọn"]] as [n, t] (t)}
        <div class="lp-stat"><span class="lp-stat-n">{n}</span><span class="t-small c-secondary">{t}</span></div>
      {/each}
    {/if}
  </section>

  <section class="lp-section lp-in" id="views">
    <p class="t-overline c-accent">Một cấu hình · tám góc nhìn</p>
    <h2 class="lp-h2">Tám câu hỏi về cùng một cấu hình</h2>
    <p class="lp-sub">Bạn chọn cấu hình một lần, rồi sang trang nào cũng được giữ nguyên — so sánh, chia GPU hay ước tốc độ mà không phải nhập lại.</p>
    <div class="lp-bento">
      {#if d}
        {#each ORDER as f (f)}
          <a class="card lp-q" class:wide={SPAN[f]} href={href(f)}>
            <div class="lp-thumb" aria-hidden="true"><Thumb kind={f} w={SPAN[f] ? 480 : 220} h={86} /></div>
            <div class="row" style="gap:8px;align-items:flex-start"><span class="t-h4 grow">{PAGES.find((x) => x[0] === f)?.[1]}</span><Icon name="arrow-up-right" /></div>
            <span class="t-small c-secondary">{ABOUT[f]}</span>
          </a>
        {/each}
      {/if}
    </div>
  </section>

  <section class="lp-section lp-in" id="hardware">
    <div class="lp-head-row">
      <div>
        <p class="t-overline c-accent">Phần cứng phổ biến</p>
        <h2 class="lp-h2">Thử nhanh với phần cứng phổ biến</h2>
        <p class="lp-sub">{tile0 ? `Kết luận tính cho ${name} · ${tile0.quant} · ${ctxLabel(tile0.ctx)}. Bấm một thẻ để thử trong công cụ.` : "Bấm một thẻ để thử trong công cụ."}</p>
      </div>
      <a class="btn" href={tile0 ? fitHref(tile0) : "/fit.html"}>{d ? `Xem cả ${d.hardware.length} phần cứng ` : "Xem cả phần cứng "}<Icon name="arrow-right" /></a>
    </div>
    <div class="lp-tiles">
      {#if d && tile0}
        {#each FEATURED.map((id) => d.hardware.find((x) => x.id === id)).filter((x) => !!x) as h (h.id)}
          {@const t = quickFit(d, { ...tile0, hw: h.id })}
          {@const gb = h.fields.memory_gb.value as number}
          {@const frac = h.fields.gpu_memory_fraction_default?.value as number | undefined}
          {@const pct = t ? Math.round((t.used.typical / t.capacityBytes) * 100) : null}
          <a class="card lp-tile" class:sel={h.id === tile0.hw} href={fitHref({ ...tile0, hw: h.id })}>
            <div class="row" style="justify-content:space-between;gap:8px"><span class="t-overline c-tertiary">{VENDOR[h.vendor ?? ""] ?? h.vendor ?? ""}</span>{#if t}<Badge v={t.verdict} />{/if}</div>
            <span class="t-h4">{shortHw(h)}</span>
            <div class="row" style="gap:6px;align-items:baseline"><span class="lp-gb">{gb}</span><span class="t-small c-tertiary">{frac ? `GB · GPU dùng ${Math.round(gb * frac)} GB` : "GB"}</span></div>
            <div class="lp-meter"><i style="width:{Math.min(100, pct ?? 0)}%;background:var(--status-{t ? vcls(t.verdict) : 'tight'})"></i></div>
            <div class="row t-mono-s c-tertiary" style="justify-content:space-between"><span>{pct == null ? "—" : `model dùng ${pct}%`}</span><span>{h.fields.memory_bandwidth_gbs?.value ?? "—"} GB/s</span></div>
          </a>
        {/each}
      {/if}
    </div>
  </section>

  <section class="lp-section lp-in lp-trust" id="receipts">
    <div>
      <p class="t-overline c-accent">Rõ ràng, kiểm chứng được</p>
      <h2 class="lp-h2">Bấm vào bất kỳ con số nào để xem nó được tính ra sao</h2>
      <ul class="lp-bullets">
        <li><span class="picker-logo"><Icon name="file-code" /></span><div><b>Dữ liệu nào cũng có nguồn</b><p>Kích thước model lấy từ file config.json của từng bản phát hành; thông số card lấy từ trang của hãng.</p></div></li>
        <li><span class="picker-logo"><Icon name="ruler" /></span><div><b>Mỗi con số là một khoảng, không phải một điểm</b><p>Khoảng thấp–cao dựa trên sai lệch thật khi so với máy chạy thật (90% trường hợp nằm trong khoảng này), không phải đoán.</p></div></li>
        <li><span class="picker-logo"><Icon name="book-open" /></span><div><b>Mã nguồn và dữ liệu mở</b><p>Công thức, dữ liệu và các ca kiểm thử đều công khai trên GitHub — thấy sai là góp ý hoặc sửa được ngay.</p></div></li>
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
        <h2 class="lp-h2" style="max-width:620px">Biết mình cần bao nhiêu VRAM trước khi mua hay thuê card.</h2>
        <p class="lp-sub">Miễn phí · không cần đăng nhập · tính ngay trên máy bạn, không gửi gì đi.</p>
      </div>
      <div class="lp-closer-cta">
        <a class="btn primary l" href={href("fit.html")}>Kiểm tra cấu hình <Icon name="arrow-right" /></a>
        <a class="btn l" href={GITHUB} target="_blank" rel="noopener">Mã nguồn và dữ liệu <Icon name="arrow-up-right" /></a>
      </div>
    </div>
  </section>
</main>

<footer class="lp-foot lp-in">
  <div class="lp-foot-top">
    <div style="max-width:320px"><a class="logo" href="/"><span class="logo-mark" aria-hidden="true"><i></i><i></i><i></i></span><span>FitLens</span></a>
      <p class="t-small c-tertiary" style="margin-top:12px">Model LLM nào chạy vừa GPU của bạn? Ước lượng bộ nhớ và tốc độ, có nguồn và dải sai số.</p></div>
    <div class="lp-foot-cols">
      {#if d}
        {#each [["Công cụ", [["Kiểm tra cấu hình", href("fit.html")], ["Context tối đa", href("curve.html")], ["Chọn quant", href("matrix.html")], ["So sánh", href("compare.html")]]],
          ["Dữ liệu", [[`${d.models.length} model`, `${GITHUB}/tree/main/data/models`], [`${d.hardware.length} phần cứng`, `${GITHUB}/tree/main/data/hardware`], ["Mức quant", `${GITHUB}/tree/main/data/quant`], ["Phương pháp", METHOD]]],
          ["Dự án", [["GitHub", GITHUB], ["Báo lỗi dữ liệu", `${GITHUB}/issues`]]]] as [hd, links] (hd)}
          <div class="lp-foot-col"><span class="t-small" style="font-weight:500">{hd}</span>
            {#each links as [t, u] (t)}<a href={u} target={u.startsWith("http") ? "_blank" : undefined} rel={u.startsWith("http") ? "noopener" : undefined}>{t}</a>{/each}</div>
        {/each}
      {/if}
    </div>
  </div>
  <div class="lp-foot-bottom"><span class="t-caption c-tertiary">© 2026 FitLens · Mã nguồn mở</span></div>
</footer>
