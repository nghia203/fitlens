<!-- ⌘K: free text ("qwen 35b 4090 32k", "2x3090") parsed on the device (ask.ts) into an answer, models, hardware and views to go to.
     A GPU count ("2x3090") is that many of each card: verdicts check the sum and each GPU (fitGpus), and the answer opens a view that
     takes a count. Different cards ("3090 + 4090") are one machine: one answer, judged as a mix (fitMix), opens the multi-GPU view. -->
<script lang="ts">
  import { goto } from "$app/navigation";
  import { page } from "$app/state";
  import Icon from "./Icon.svelte";
  import Badge from "./Badge.svelte";
  import { app } from "./app.svelte.ts";
  import { carry, ctxLabel, DEFAULTS, FEATURED, gpuCount, hwMeta, lang, MAX_GPUS, gpusOf, isMix, modelLogo, modelMeta, modelName, pageOf, PAGES, parseAsk, path, stackName, t, type Verdict } from "./core.ts";
  import { gpugrid as G } from "./vm.ts";

  let text = $state(""), active = $state(0), input: HTMLInputElement, list: HTMLDivElement;
  const prev = document.activeElement as HTMLElement | null;
  $effect(() => { input.focus(); });
  const close = () => { app.palette = false; prev?.focus?.(); };

  type Item = { ico: string; logo?: string; accent?: boolean; t: string; m: string; code?: string; v: Verdict | null; go: () => void; mono?: boolean; cls?: string; fill?: string };
  const go = (p: string, set: Record<string, string | null>) => {
    const q = new URLSearchParams(app.query);
    for (const [k, v] of Object.entries(set)) if (v != null) q.set(k, v);
    close();
    void goto(app.hrefFor(p, q));
  };
  const here = $derived(pageOf(page.url.pathname));
  const target = $derived(PAGES().some((p) => p[0] === here && here !== "index.html" && here !== "game.html") ? here : "fit.html");

  const groups = $derived.by((): [string, Item[]][] => {
    const d = app.data;
    if (!d) return [];
    const out: [string, Item[]][] = [];
    const cur = app.cfg;
    const p = parseAsk(text, d.models, d.hardware, d.quants.map((x) => x.id), FEATURED);
    const base = { model: cur.model ?? DEFAULTS.model, hw: cur.hw ?? DEFAULTS.hw, quant: cur.quant ?? DEFAULTS.quant, ctx: cur.ctx || DEFAULTS.ctx };
    const has = <T extends { id: string }>(xs: T[], id: string, f: string) => (xs.some((x) => x.id === id) ? id : f);
    const want = { model: p.models[0] ?? has(d.models, base.model, d.models[0].id), hw: p.hw[0] ?? has(d.hardware, base.hw, d.hardware[0].id),
      quant: p.quant ?? has(d.quants, base.quant, d.quants[0].id), ctx: p.ctx ?? base.ctx };
    // "3090 + 4090": the GPUs of one machine, which only the multi-GPU view takes; its answer replaces the one-card ones, the models
    // are judged on it, and each card is listed with its own count in it. "3090 + 3090" is "2x3090".
    const gs = gpusOf(text, d.hardware, FEATURED, MAX_GPUS), mix = gs && isMix(gs) ? gs : null;
    // Naming a card without a count means one card; naming none keeps the current setup's count.
    const n = (gs && !mix ? gs.length : p.gpus) ?? (p.hw.length ? 1 : cur.ngpu), nG = gpuCount(d, { hw: want.hw, ngpu: n });
    const nOf = (id: string) => (mix ? Math.max(1, mix.filter((x) => x === id).length) : n);
    const cfgOf = (m: string, h: string) => {
      const max = d.models.find((x) => x.id === m)?.fields.max_context?.value as number | undefined;
      return { model: m, hw: h, quant: want.quant, kv: "f16" as const, ctx: max ? Math.min(max, want.ctx) : want.ctx, seq: 1, ngpu: nOf(h) };
    };
    const verdictOf = (m: string, h: string) => { try { return G.fitGpus(d, cfgOf(m, h)).fit.verdict; } catch { return null; } };
    const hwName = (id: string) => stackName(d, { ngpu: nOf(id) }, d.hardware.find((h) => h.id === id)!);
    const mixName = mix && [...new Set(mix)].map(hwName).join(" + ");
    const onMix = (m: string) => { try { return G.fitMix(d, cfgOf(m, mix![0]), mix!).fit.verdict; } catch { return null; } };
    const openMix = (model: string) => go("gpugrid.html", { model, hw: mix![0], quant: want.quant, ctx: String(want.ctx), gpus: mix!.join(",") });
    // A count needs a view that takes one; the others would compute for one GPU.
    const to = nG > 1 && !app.bar?.gpus ? "fit.html" : target;
    // Hardware but no model: "what runs on it?" comes first (the reverse search).
    if (mix) {
      const mName = modelName(want.model).replace(/-/g, " ");
      out.push(["", [{ ico: "server", accent: true, cls: "answer", t: t(`${mName} có chạy trên ${mixName} với ${ctxLabel(want.ctx)} không?`, `Does ${mName} run on ${mixName} with ${ctxLabel(want.ctx)}?`),
        m: t("Hiểu thành: ", "Read as: "), code: `${modelName(want.model)} · ${mixName} · ${want.quant} · ${ctxLabel(want.ctx)}`, v: onMix(want.model), go: () => openMix(want.model) }]]);
    }
    else if (p.hw.length && !p.models.length) out.push(["", [{ ico: "search", accent: true, cls: "answer", t: t(`Model nào chạy được trên ${hwName(want.hw)}${p.ctx ? ` với ${ctxLabel(want.ctx)}` : ""}?`, `Which models run on ${hwName(want.hw)}${p.ctx ? ` with ${ctxLabel(want.ctx)}` : ""}?`),
      m: t("Mở danh sách: ", "Open the list: "), code: `${hwName(want.hw)} · ${ctxLabel(want.ctx)}`, v: null, go: () => go("find.html", { hw: want.hw, ctx: String(want.ctx), ngpu: String(nG) }) }]]);
    if (!mix && (p.models.length || p.hw.length || p.ctx || p.quant)) {
      const mName = modelName(want.model).replace(/-/g, " ");
      const set = { model: want.model, hw: want.hw, quant: want.quant, ctx: String(want.ctx), ngpu: String(nG) };
      out.push(["", [{ ico: "sparkles", accent: true, cls: p.hw.length && !p.models.length ? undefined : "answer", t: t(`${mName} có chạy trên ${hwName(want.hw)} với ${ctxLabel(want.ctx)} không?`, `Does ${mName} run on ${hwName(want.hw)} with ${ctxLabel(want.ctx)}?`),
        m: t("Hiểu thành: ", "Read as: "), code: `${modelName(want.model)} · ${hwName(want.hw)} · ${want.quant} · ${ctxLabel(want.ctx)}`,
        v: verdictOf(want.model, want.hw), go: () => go(to, set) }]]);
    }
    const words = text.trim();
    const ms = (p.models.length ? p.models : words ? [] : [base.model]).slice(0, 5).map((id) => d.models.find((m) => m.id === id)!).filter(Boolean);
    if (ms.length) out.push([`Model · ${t("verdict trên", "verdict on")} ${mixName ?? hwName(want.hw)} · ${ctxLabel(want.ctx)}`, ms.map((m) => ({ ico: "", logo: modelLogo(m.id), t: modelName(m.id), m: modelMeta(m),
      v: mix ? onMix(m.id) : verdictOf(m.id, want.hw), go: () => (mix ? openMix(m.id) : go(target, { model: m.id })), mono: true, fill: `${modelName(m.id)} ${mixName ?? hwName(want.hw)} ${ctxLabel(want.ctx).toLowerCase()}` }))]);
    if (p.hw.length) out.push([`${t("Phần cứng · verdict cho", "Hardware · verdict for")} ${modelName(want.model)}`, (mix ? [...new Set(mix)] : p.hw).slice(0, 4).map((id) => {
      const h = d.hardware.find((x) => x.id === id)!;
      return { ico: "microchip", t: hwName(id), m: hwMeta(h), v: verdictOf(want.model, id), go: () => go(to, { hw: id, ngpu: String(gpuCount(d, { hw: id, ngpu: nOf(id) })) }), fill: `${modelName(want.model)} ${hwName(id)} ${ctxLabel(want.ctx).toLowerCase()}` };
    })]);
    const views = PAGES().filter(([pg]) => pg !== "index.html");
    const vw = p.rest.length ? views.filter(([, q, l]) => p.rest.every((w) => `${q} ${l}`.toLowerCase().includes(w))) : views;
    const goto_: Item[] = p.models.length || p.hw.length
      ? [{ ico: "trending-up", t: t(`Context tối đa của ${modelName(want.model)}`, `Max context of ${modelName(want.model)}`), m: t("Đi tới view · giữ cấu hình", "Go to the view · keep the setup"), v: null, go: () => go("curve.html", { model: want.model, hw: want.hw, quant: want.quant, ngpu: String(nG) }) },
        { ico: "columns-2", t: t("So sánh với cấu hình hiện tại", "Compare with the current setup"), m: t("Đi tới view · giữ cấu hình", "Go to the view · keep the setup"), v: null, go: () => {
          const c = carry(new URLSearchParams(app.query), "compare.html");
          const now = c.get("c") ?? [base.model, base.hw, base.quant, base.ctx].join(",");
          close();
          void goto(`${path("compare.html")}?${new URLSearchParams([["c", now], ["c", [want.model, want.hw, want.quant, want.ctx, ...(nG > 1 ? [nG] : [])].join(",")], ["pin", "0"]])}`);
        } }]
      : vw.map(([pg, q, l, ic]) => ({ ico: ic, t: l, m: q, v: null, go: () => go(pg, {}) }));
    if (goto_.length) out.push([t("Đi tới", "Go to"), goto_]);
    return out;
  });
  const items = $derived(groups.flatMap(([, its]) => its));
  $effect.pre(() => { active = Math.min(active, Math.max(0, items.length - 1)); });

  function keys(e: KeyboardEvent) {
    if (e.key === "Escape") { e.preventDefault(); e.stopPropagation(); close(); }
    else if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      active = (active + (e.key === "ArrowDown" ? 1 : -1) + items.length) % Math.max(1, items.length);
      queueMicrotask(() => list.querySelector(`#pal-${active}`)?.scrollIntoView({ block: "nearest" }));
    } else if (e.key === "Enter" && items[active]) { e.preventDefault(); items[active].go(); }
    else if (e.key === "Tab") { e.preventDefault(); const f = items[active]?.fill; if (f) { text = f; active = 0; } input.focus(); }
  }
</script>

<div class="palette" role="presentation" onclick={(e) => { if (e.target === e.currentTarget) close(); }}>
  <div class="palette-box" role="dialog" aria-modal="true" aria-label={t("Tìm nhanh", "Quick search")} tabindex="-1" onkeydown={keys}>
    <div class="palette-in"><Icon name="search" size={20} />
      <input type="text" bind:this={input} bind:value={text} oninput={() => (active = 0)} placeholder={t("Hỏi: “qwen 35b 4090 32k”, “2x3090”, “so sánh”…", "Ask: “qwen 35b 4090 32k”, “2x3090”, “compare”…")} aria-label={t("Tìm hoặc hỏi", "Search or ask")}
        role="combobox" aria-expanded="true" aria-controls="pal-list" autocomplete="off" spellcheck="false" aria-activedescendant={items.length ? `pal-${active}` : ""} />
      <button type="button" class="kbd" onclick={close} aria-label={t("Đóng", "Close")}>esc</button></div>
    <div class="palette-list" id="pal-list" role="listbox" aria-label={t("Kết quả", "Results")} bind:this={list}>
      {#if !app.data}<div class="pop-empty">{t("Đang tải dữ liệu…", "Loading data…")}</div>
      {:else}
        {#each groups as [g, its], gi (gi)}
          {#if g}<div class="pop-group field-label">{g}</div>{/if}
          {#each its as it (it)}
            {@const k = items.indexOf(it)}
            <button type="button" role="option" id="pal-{k}" class="p-item {it.cls ?? ''}" class:active={k === active} aria-selected={k === active} tabindex="-1" onclick={it.go}>
              <span class="p-ico" class:accent={it.accent}>{#if it.logo}{it.logo}{:else}<Icon name={it.ico} />{/if}</span>
              <span class="grow"><div class="t" class:mono={it.mono}>{it.t}</div><div class="m">{#if it.code}<span>{it.m}<code>{it.code}</code></span>{:else}{it.m}{/if}</div></span>
              {#if it.v}<Badge v={it.v} />{/if}
            </button>
          {/each}
        {:else}
          <div class="pop-empty">{#if lang() === "en"}Nothing found. Try: a model name (<code>qwen 35b</code>), hardware (<code>4090</code>, <code>m4 max</code>), context (<code>32k</code>), quant (<code>q4</code>) or <code>2x3090</code>.{:else}Không tìm thấy gì. Thử: tên model (<code>qwen 35b</code>), phần cứng (<code>4090</code>, <code>m4 max</code>), context (<code>32k</code>), quant (<code>q4</code>) hoặc <code>2x3090</code>.{/if}</div>
        {/each}
      {/if}
    </div>
    <div class="palette-foot"><span class="kbd">↑</span><span class="kbd">↓</span>{t("chọn", "select")}<span class="kbd">↵</span>{t("áp dụng", "apply")}<span class="kbd">tab</span>{t("điền nốt", "complete")}
      <span class="end">{t("Phân tích câu hỏi ngay trên máy · không gửi đi đâu", "Read on your device · nothing is sent anywhere")}</span></div>
  </div>
</div>
