<!-- "So với máy thật": paste the startup log of llama.cpp or vLLM; each measured buffer sits next to the estimate. Read in the browser only. -->
<script lang="ts">
  import Icon from "./Icon.svelte";
  import { app } from "./app.svelte.ts";
  import { fmt, lang, num1, t } from "./core.ts";
  import { runlog as RL } from "./vm.ts";
  import type { RunLog, Row } from "../../../ui/src/runlog.ts";
  import type { Source } from "../../../ui/src/fitbar.ts";
  type Analysis = { rows: Row[]; mismatch: string[]; apply?: () => void; applyLabel?: string; other?: string; info?: string };
  let { expect, analyze }: { expect: "llama.cpp" | "vllm"; analyze: (l: RunLog) => Analysis } = $props();
  const KEY = $derived(`fitlens:log:${expect}`);
  let text = $state(""); // restored from the session below
  let ready = false;
  $effect(() => { if (!ready) { try { text = sessionStorage.getItem(KEY) ?? ""; } catch { /* private mode */ } ready = true; } });
  $effect(() => { const x = text; if (!ready) return; try { if (x) sessionStorage.setItem(KEY, x); else sessionStorage.removeItem(KEY); } catch { /* private mode */ } });
  const log = $derived(text.trim() ? RL.parseLog(text) : null);
  const res = $derived(log ? analyze(log) : null);
  const v = $derived(res && !res.mismatch.length && !res.other ? RL.verdict(res.rows) : null);
  const sources: Source[] = $derived(RL.SOURCES[expect === "vllm" ? "vllm" : "llama"]);
  const val = (r: Row, x: number) => (r.key === "total" && expect === "vllm" ? Math.round(x).toLocaleString(lang()) : fmt(x, app.unit));
  const rng = (r: Row) => r.predicted ? (r.key === "total" && expect === "vllm" ? `${val(r, r.predicted.low)} – ${val(r, r.predicted.high)}` : `${num1(r.predicted.low, app.unit)} – ${num1(r.predicted.high, app.unit)} ${app.unit}`) : "";
  const pct = (e: number) => (Math.abs(e) < 0.0005 ? "0%" : `${e > 0 ? "+" : "−"}${Math.abs(e * 100).toFixed(Math.abs(e) < 0.1 ? 1 : 0)}%`);
  const what = $derived(expect === "vllm" ? t("log khởi động của vllm serve", "the startup log of vllm serve") : t("log khởi động của llama-server / llama-cli", "the startup log of llama-server / llama-cli"));
</script>
<section class="card pad" style="gap:14px">
  <div class="section-head"><Icon name="gauge" /><h2 class="t-h3">{t("So với máy thật", "Check against your machine")}</h2>
    <span class="end">{t("Log chỉ được đọc trong trình duyệt, không gửi đi đâu", "The log is read in your browser and sent nowhere")}</span></div>
  <textarea class="log-in t-mono" rows={text ? 4 : 2} spellcheck="false" bind:value={text}
    placeholder={t(`Dán ${what} vào đây để đặt số đo thật cạnh dự đoán`, `Paste ${what} here to set the real numbers next to the estimate`)}
    aria-label={t("Log khởi động", "Startup log")}></textarea>
  {#if text.trim() && !log}
    <p class="t-small c-tertiary">{t("Không thấy dòng nào FitLens đọc được (ví dụ \"model buffer size\", \"KV buffer size\", \"Available KV cache memory\").", "No line FitLens can read (such as \"model buffer size\", \"KV buffer size\", \"Available KV cache memory\").")}</p>
  {:else if res}
    {#if res.other}<div class="alert info"><Icon name="info" /><span>{res.other}</span></div>{/if}
    {#if res.mismatch.length}
      <div class="alert"><Icon name="triangle-alert" /><span class="grow">{t("Log chạy với cấu hình khác màn hình", "The log ran with a different setup than the screen")}: {res.mismatch.join(", ")}.</span>
        {#if res.apply}<button type="button" class="btn s" onclick={res.apply}>{res.applyLabel ?? t("Dùng cấu hình trong log", "Use the log's setup")}</button>{/if}</div>
    {/if}
    {#if res.info}<p class="t-small c-secondary">{res.info}</p>{/if}
    {#if v}<div class="log-verdict {v.tone}"><Icon name={v.tone === "ok" ? "check" : "triangle-alert"} size={16} />{v.text}</div>{/if}
    {#if res.rows.length}
      <table class="log-table">
        <thead><tr><th>{t("Phần", "Part")}</th><th class="n">{t("Đo được", "Measured")}</th><th class="n">{t("Dự đoán", "Predicted")}</th><th class="n">{t("Lệch", "Gap")}</th></tr></thead>
        <tbody>
          {#each res.rows as r (r.key)}
            <tr class:sum={r.key === "total"}>
              <td><div>{r.label}</div><div class="t-caption c-tertiary">{r.note}</div></td>
              <td class="n t-mono">{val(r, r.measured)}</td>
              <td class="n t-mono">{#if r.predicted}{val(r, r.predicted.typical)}<div class="t-caption c-tertiary">{rng(r)}</div>{:else}<span class="c-tertiary">—</span>{/if}</td>
              <td class="n">{#if r.err != null}<span class="log-gap" class:in={r.inRange} class:far={!r.inRange && Math.abs(r.err) > 0.25}>{r.inRange ? t("trong dải", "in range") : pct(r.err)}</span>
                {#if r.inRange}<div class="t-caption c-tertiary">{pct(r.err)}</div>{/if}{:else}<span class="c-tertiary">—</span>{/if}</td>
            </tr>
          {/each}
        </tbody>
      </table>
    {/if}
  {/if}
  <div class="t-caption c-tertiary">{t("Định dạng dòng log theo", "Log line formats from")} {#each sources as s, i (s.url)}{i ? " · " : ""}<a href={s.url} target="_blank" rel="noopener" title={s.title}>{s.url.split("/").pop()!.split("#")[0]}</a>{/each}</div>
</section>
