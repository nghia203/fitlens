<!-- The Inspector ("receipt"): formula → inputs → sources → warnings for the part the view asked about. -->
<script lang="ts">
  import Icon from "./Icon.svelte";
  import { app } from "./app.svelte.ts";
  import { sourceLabel, t, UNVERIFIED } from "./core.ts";
  let box: HTMLElement;
  let lastFocus: HTMLElement | null = null;
  // Opening scrolls to the top; on narrow screens (an overlay there) focus moves in and comes back on close.
  $effect.pre(() => { if (app.insp && !lastFocus) lastFocus = document.activeElement as HTMLElement; });
  $effect(() => {
    if (app.insp) { box.scrollTop = 0; if (innerWidth < 1280) (box.querySelector(".insp-head button") as HTMLElement)?.focus(); }
    else if (lastFocus) { if (innerWidth < 1280) lastFocus.focus(); lastFocus = null; }
  });
  $effect(() => { document.body.classList.toggle("insp-open", !!app.insp); });
  const uniq = (srcs: { url: string; title?: string; retrieved_at: string }[]) => srcs.filter((s, i) => srcs.findIndex((x) => x.url === s.url) === i);
</script>

<aside class="inspector" hidden={!app.insp} aria-labelledby="insp-title" bind:this={box}>
  {#if app.insp}
    {@const o = app.insp}
    <div class="insp-head"><Icon name="scan-search" /><h2 id="insp-title">{t("Chi tiết", "Details")} · {o.title}</h2>
      <button type="button" class="btn ghost s icon" title={t("Đóng (Esc)", "Close (Esc)")} aria-label={t("Đóng (Esc)", "Close (Esc)")} onclick={() => app.closeInspector()}><Icon name="x" /></button></div>
    <div class="insp-body">
      {#if o.head}
        <div class="insp-sec"><span class="field-label">{o.head.label}</span>
          <div class="insp-big">{o.head.value}{#if o.head.unit}<small>{o.head.unit}</small>{/if}</div>
          {#if o.head.sub}<div class="t-mono-s c-tertiary">{o.head.sub}</div>{/if}
          {@render o.head.extra?.()}
        </div>
      {/if}
      {#each o.details as d, i (i)}
        {@const srcs = uniq(d.inputs.flatMap((x) => x.sources ?? []))}
        {@const unv = d.inputs.filter((x) => x.status === "provisional").map((x) => x.name)}
        <div class="insp-sec">
          {#if o.details.length > 1 || !o.head}<div class="t-h4">{d.title}</div>{/if}
          <span class="field-label">{t("Công thức", "Formula")}</span>
          <div class="code">{#each d.formula.split(/;\s+/) as l, k (k)}<div class:k={!k}>{l}</div>{/each}</div>
          {#if d.inputs.length}
            <span class="field-label" style="margin-top:8px">{t("Đầu vào", "Inputs")}</span>
            <div class="kv-table">
              {#each d.inputs as x, k (k)}
                <div class="kv-row"><span class="n">{x.name}</span><span class="v">{x.value}</span><span class="s" class:unv={x.status === "provisional"}>{sourceLabel(x)}</span>
                  {#if x.note}<span class="note">{x.note}</span>{/if}</div>
              {/each}
            </div>
          {/if}
          {#if srcs.length}
            <span class="field-label" style="margin-top:8px">{t("Nguồn", "Sources")}</span>
            {#each srcs.slice(0, 8) as s (s.url)}
              <div class="insp-src"><Icon name="external-link" size={14} /><span>{#if s.url.startsWith("gguf:")}{s.title}{:else}<a href={s.url} target="_blank" rel="noopener">{s.title ?? s.url.replace(/^https?:\/\//, "")}</a>{/if} <small>{t("lấy ngày", "retrieved")} {s.retrieved_at}</small></span></div>
            {/each}
            {#if srcs.length > 8}<div class="insp-note">{t(`+ ${srcs.length - 8} nguồn khác trong bảng đầu vào`, `+ ${srcs.length - 8} more sources in the inputs table`)}</div>{/if}
          {/if}
          {#if unv.length}<div class="alert"><Icon name="triangle-alert" /><span>{unv.join(", ")}: {UNVERIFIED()} {t("(chưa có số đo thật hoặc chưa qua kiểm chứng)", "(no real measurement or not checked yet)")}.</span></div>{/if}
          {#if d.note}<div class="alert info"><Icon name="info" /><span>{d.note}</span></div>{/if}
        </div>
      {/each}
    </div>
  {/if}
</aside>
