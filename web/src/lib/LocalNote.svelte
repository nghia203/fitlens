<!-- What the GGUF file from this machine is, shown on every view while it is the selected model. -->
<script lang="ts">
  import Icon from "./Icon.svelte";
  import { app } from "./app.svelte.ts";
  import { fmt, modelName, t } from "./core.ts";
  const lm = $derived(app.local);
  const pct = (x: number) => `${Math.round(x * 100)}%`;
</script>
{#if lm && app.cfg.model === lm.model.id}
  {@const s = lm.summary}
  <div class="alert info" role="note" style="align-items:center">
    <Icon name="file-code" />
    <span class="grow">
      <b class="c-primary">{t("File trên máy", "Local file")}: {s.name}</b> · {s.arch} · {fmt(s.bytes, app.unit)} · {s.bpw.toFixed(2)} {t("bit/trọng số", "bits/weight")}
      ({s.types.slice(0, 3).map(([n, x]) => `${n} ${pct(x)}`).join(", ")}){s.files > 1 ? t(` · ${s.files} phần`, ` · ${s.files} parts`) : ""}.
      {t("Trọng số tính đúng theo kiểu từng tensor trong file.", "Weights follow each tensor's own type in the file.")}
      {#if lm.kvFrom}{t(`KV cache theo hồ sơ ${modelName(lm.kvFrom)}.`, `KV cache from the ${modelName(lm.kvFrom)} profile.`)}{/if}
      {#each lm.notes.filter((n) => !lm.kvFrom || !n.includes(lm.kvFrom)) as n (n)} {n}{/each}
    </span>
    <button type="button" class="btn s ghost" onclick={() => app.closeGguf()}><Icon name="x" />{t("Bỏ file", "Close file")}</button>
  </div>
{/if}
