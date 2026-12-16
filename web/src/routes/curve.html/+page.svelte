<!-- View 2 "Context tối đa", spike port of the headline only. Runs ui/src/worker.ts (bisection over fitMemory) to check workers under Vite. -->
<script lang="ts">
  import { app } from "#lib/app.svelte.ts";
  import Icon from "#lib/Icon.svelte";
  import { tw } from "#lib/tween.ts";
  import { ctxLabel, DESC, fitInput, maxContextText, vcls, type CurveResult } from "#lib/core.ts";

  let worker: Worker | null = null, id = 0;
  let res = $state.raw<CurveResult | null>(null), err = $state<string | null>(null);
  $effect(() => () => worker?.terminate());
  $effect(() => {
    if (!app.data) return;
    const input = fitInput(app.data, app.cfg);
    const modelMax = (app.data.models.find((m) => m.id === app.cfg.model)?.fields.max_context?.value as number | undefined) ?? 262144;
    if (!worker) {
      worker = new Worker(new URL("../../../../ui/src/worker.ts", import.meta.url), { type: "module" });
      worker.onmessage = (e) => { if (e.data.id !== id) return; err = e.data.error ?? null; res = e.data.curve ?? null; };
    }
    worker.postMessage({ id: ++id, curve: { input, modelMax } });
  });
  const head = $derived(res ? maxContextText(res.max) : null);
  const n = (x: number | null) => (x == null ? "—" : ctxLabel(x));
</script>

<svelte:head><title>FitLens — Context tối đa là bao nhiêu?</title><meta name="description" content={DESC["curve.html"]} /></svelte:head>

<div class="view-head"><div><h1 class="t-h2" id="title">Context tối đa là bao nhiêu?</h1><p>{DESC["curve.html"]}</p></div><div class="actions"></div></div>
{#if err}<div class="alert error" role="alert"><Icon name="triangle-alert" /><span class="grow">{err}</span></div>
{:else if !res || !head}<div class="skel" style="height:140px"></div>
{:else}
  <section class="card pad"><div class="verdict-title {vcls(head.verdict)}">{head.text}</div></section>
  <div class="grid-3">
    {#each [["fits", "Chắc chắn vừa", res.max.high, "cả cận trên của dải sai số"], ["tight", "Điển hình", res.max.typical, "giá trị điển hình chạm dung lượng"], ["nofit", "Lạc quan", res.max.low, "cận dưới của dải sai số"]] as [dot, label, x, sub] (label)}
      <div class="card stat"><div class="stat-label"><span class="dot {dot}"></span>{label}</div><div class="stat-value c-{dot}" use:tw={n(x as number | null)}></div><div class="stat-sub">{sub}</div></div>
    {/each}
  </div>
{/if}
