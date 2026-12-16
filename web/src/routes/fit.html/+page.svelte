<!-- View 1 "Kiểm tra cấu hình", spike port: verdict, fit bar, breakdown. Numbers: engine fitMemory + buildView (ui/src/fitbar.ts), run here directly. -->
<script lang="ts">
  import { app } from "#lib/app.svelte.ts";
  import FitBar from "#lib/FitBar.svelte";
  import Icon from "#lib/Icon.svelte";
  import { tw } from "#lib/tween.ts";
  import { buildView, DESC, fmt, num1, quickFit, rangeGB, shortHw, vcls } from "#lib/core.ts";

  const r = $derived(app.data ? quickFit(app.data, app.cfg) : null);
  const v = $derived(app.data && r ? buildView(app.data, app.cfg, r, app.unit) : null);
  const h = $derived(app.data?.hardware.find((x) => x.id === app.cfg.hw));
  const k = $derived(v ? vcls(v.verdict) : "tight");
  const TITLE = { fits: "Chạy vừa", tight: "Hơi sát, chưa chắc", nofit: "Không chạy vừa" };
  const TAIL = { fits: "Dù ước lượng lệch về phía xấu, vẫn còn dư chỗ.", tight: "Con số sát dung lượng, nên có thể vừa, có thể không — tuỳ máy thật.", nofit: "Dù ước lượng lệch về phía tốt, vẫn thiếu chỗ." };
  const ICON = { fits: "check", tight: "equal-approximately", nofit: "x" };
  const PARTS = [["weights", "Trọng số"], ["kv", "KV cache"], ["recurrent", "Trạng thái hồi quy"], ["free", "Còn trống"]] as const;

  function card(p: string) {
    const u = app.unit, res = r!;
    if (p === "weights") {
      const q = app.data!.quants.find((x) => x.id === app.cfg.quant)!;
      return { value: fmt(res.weights.typical, u), rng: rangeGB(res.weights, u), note: `${Math.round((res.weights.typical / res.used.typical) * 100)}% · ${q.id} = ${q.entry.value} bit/trọng số` };
    }
    if (p === "kv") return { value: fmt(res.kv.typical, u), rng: rangeGB(res.kv, u), note: "" };
    if (p === "recurrent") return res.recurrent && res.recurrent.typical > 0
      ? { value: fmt(res.recurrent.typical, u), rng: rangeGB(res.recurrent, u), note: "Cố định, không tăng theo context" }
      : { value: "—", rng: "không áp dụng", note: "Model không có layer hồi quy" };
    const free = res.capacityBytes - res.used.typical;
    return { value: free >= 0 ? fmt(free, u) : `−${fmt(-free, u)}`, rng: `${num1(res.capacityBytes - res.used.high, u)} – ${num1(res.capacityBytes - res.used.low, u)} ${u}`,
      note: res.capacityBytes - res.used.high < 0 ? (free < 0 ? "Thiếu bộ nhớ ở giá trị điển hình" : "Có thể âm ở cận trên dải sai số") : "Còn dư cả ở cận trên dải sai số" };
  }
</script>

<svelte:head><title>FitLens — Kiểm tra cấu hình</title><meta name="description" content={DESC["fit.html"]} /></svelte:head>

<div class="view-head"><div><h1 class="t-h2" id="title">Kiểm tra cấu hình</h1><p>{DESC["fit.html"]}</p></div><div class="actions"></div></div>
{#if !app.data}
  <div class="skel" style="height:220px"></div><div class="skel" style="height:140px"></div>
{:else if !r || !v || !h}
  <div class="alert error" role="alert"><Icon name="triangle-alert" /><span class="grow">Không tính được cấu hình này.</span></div>
{:else}
  {@const frac = h.fields.gpu_memory_fraction_default?.value as number | undefined}
  <section class="card pad" aria-live="polite">
    <div class="verdict-row">
      <span class="verdict-icon {k} l" aria-hidden="true"><Icon name={ICON[k]} size={20} /></span>
      <div class="grow">
        <div class="verdict-title {k}">{TITLE[k]}{#if v.unverified}<span class="badge" title="Có đầu vào chưa có số đo thật hoặc chưa qua kiểm chứng"><Icon name="info" size={12} />Dữ liệu chưa xác minh</span>{/if}</div>
        <p class="verdict-text">Cần <b>{fmt(r.used.typical, app.unit)}</b> (dải {rangeGB(r.used, app.unit)}) trên
          <b>{frac ? `${fmt(r.capacityBytes, app.unit)} (${Math.round(frac * 100)}% của ${h.fields.memory_gb.value} GB)` : fmt(r.capacityBytes, app.unit)}</b> của {shortHw(h)}. {TAIL[k]}</p>
      </div>
    </div>
    <FitBar segments={v.segments.filter((s) => s.part !== "free")} capacity={r.capacityBytes} band={r.used} unit={app.unit} capLabel="Dung lượng {num1(r.capacityBytes, app.unit)} {app.unit} · {shortHw(h)}" />
    <div class="legend" style="margin-top:12px">
      {#each PARTS as [p, l] (p)}<span><i class="sw sw-{p}" aria-hidden="true"></i>{l}</span>{/each}
      <span class="end"><Icon name="info" size={14} />Chưa tính overhead / activation</span>
    </div>
  </section>
  <div class="grid-4">
    {#each PARTS as [p, l] (p)}
      {@const c = card(p)}
      <div class="card part-card"><div class="head"><i class="sw sw-{p}" aria-hidden="true"></i>{l}</div><div class="num" use:tw={c.value}></div><div class="rng">{c.rng}</div><div class="note">{c.note}</div></div>
    {/each}
  </div>
{/if}
