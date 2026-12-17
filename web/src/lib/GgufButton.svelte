<!-- "Mở file GGUF": reads only the header of a .gguf on this machine (every shard of a split model), nothing is uploaded. -->
<script lang="ts">
  import Icon from "./Icon.svelte";
  import { app } from "./app.svelte.ts";
  import { t } from "./core.ts";
  let { compact = false }: { compact?: boolean } = $props();
  let input: HTMLInputElement, busy = $state(false);
  async function pick() {
    const files = [...(input.files ?? [])];
    input.value = "";
    if (!files.length) return;
    busy = true;
    try { await app.openGguf(files); } catch (e) { app.toast(`${t("Không đọc được file", "Could not read the file")}: ${(e as Error).message}`); } finally { busy = false; }
  }
</script>
<input type="file" accept=".gguf" multiple hidden bind:this={input} onchange={pick} />
<button type="button" class="btn" class:icon={compact} disabled={busy} title={t("Đọc header file GGUF trên máy bạn (không tải file lên). Model chia nhiều phần: chọn mọi phần.", "Read the header of a GGUF file on your machine (nothing is uploaded). A split model: pick every part.")}
  onclick={() => input.click()}><Icon name="file-code" />{#if !compact}{busy ? t("Đang đọc…", "Reading…") : t("File GGUF", "GGUF file")}{/if}</button>
