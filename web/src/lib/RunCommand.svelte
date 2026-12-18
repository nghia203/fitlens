<!-- "Chạy thử": the command for the setup on screen, one tab per runtime, with what the runtime cannot set and where the flags come from. -->
<script lang="ts">
  import Icon from "./Icon.svelte";
  import Segmented from "./Segmented.svelte";
  import { app } from "./app.svelte.ts";
  import { t } from "./core.ts";
  import type { Source } from "../../../ui/src/fitbar.ts";
  type Tab = { id: string; label: string; text: string; notes: string[]; sources: Source[] };
  let { tabs, title = t("Chạy thử cấu hình này", "Run this setup") }: { tabs: Tab[]; title?: string } = $props();
  let cur = $state<string | null>(null); // null: the first tab
  const tab = $derived(tabs.find((x) => x.id === cur) ?? tabs[0]);
  const copy = () => navigator.clipboard?.writeText(tab.text).then(() => app.toast(t("Đã sao chép lệnh", "Command copied")), () => app.toast(t("Không sao chép được", "Could not copy")));
</script>
{#if tab}
  <section class="card pad" style="gap:14px">
    <div class="section-head"><Icon name="file-code" /><h2 class="t-h3">{title}</h2>
      <span class="end">{#if tabs.length > 1}<Segmented sans small items={tabs.map((x) => ({ id: x.id, label: x.label }))} value={tab.id} label={t("Runtime", "Runtime")} onpick={(id) => (cur = id)} />{/if}</span></div>
    <div class="code run-cmd"><pre class="k">{tab.text}</pre>
      <button type="button" class="btn ghost s icon" title={t("Sao chép lệnh", "Copy command")} aria-label={t("Sao chép lệnh", "Copy command")} onclick={copy}><Icon name="copy" /></button></div>
    {#if tab.notes.length}<ul class="t-small c-secondary run-notes">{#each tab.notes as n (n)}<li>{n}</li>{/each}</ul>{/if}
    <div class="t-caption c-tertiary">{t("Tham số theo", "Flags from")} {#each tab.sources as s, i (s.url)}{i ? " · " : ""}<a href={s.url} target="_blank" rel="noopener" title={s.title}>{s.url.includes("ollama") ? "Ollama FAQ" : s.url.includes("vllm") ? "vLLM arg_utils.py" : s.url.includes("README") ? "llama-server README" : s.url.split("#")[0].split("/").pop()}</a>{/each}</div>
  </section>
{/if}
