<!-- The gear at the end of the config bar: a small form of the view's less common options. -->
<script lang="ts">
  import { t } from "./core.ts";
  import Icon from "./Icon.svelte";
  import Pop from "./Pop.svelte";
  import type { Adv } from "./app.svelte.ts";
  let { items, note }: { items: Adv[]; note?: string } = $props();
  let open = $state(false), gear = $state<HTMLButtonElement>(), form = $state<HTMLFormElement>();
  $effect(() => { if (open) (form?.querySelector("input") as HTMLElement | null)?.focus(); });
  const close = (refocus = false) => { open = false; if (refocus) gear?.focus(); };
</script>

<div class="field" data-f="adv">
  <span class="field-label" aria-hidden="true">{" "}</span>
  <button type="button" class="btn icon l" title={t("Tuỳ chọn nâng cao", "Advanced options")} aria-label={t("Tuỳ chọn nâng cao", "Advanced options")} aria-haspopup="dialog" aria-expanded={open} bind:this={gear}
    onclick={() => (open = !open)}><Icon name="sliders-horizontal" /></button>
  {#if open}
    <Pop anchor={gear} onclose={close}>
      <div style="display:contents">
        <div class="pop-head"><div class="sheet-title"><div class="t-h3">{t("Tuỳ chọn nâng cao", "Advanced options")}</div>
          <button type="button" class="btn icon" title={t("Đóng", "Close")} aria-label={t("Đóng", "Close")} onclick={() => close(true)}><Icon name="x" /></button></div>
          <span class="field-label">{t("Tuỳ chọn nâng cao", "Advanced options")}</span></div>
        <form class="pop-form" bind:this={form} onsubmit={(e) => e.preventDefault()}>
          {#each items as a (a.label)}
            {#if a.checkbox}
              <label class="field" style="flex-direction:row;align-items:center;gap:8px;cursor:pointer">
                <input type="checkbox" checked={a.get() === "1"} onchange={(e) => a.set(e.currentTarget.checked ? "1" : "0")} /><span class="field-label">{a.label}</span></label>
            {:else}
              <label class="field"><span class="field-label">{a.label}</span>
                <input class="input" type={a.text ? "text" : "number"} value={a.get()} placeholder={a.placeholder ?? ""} step={a.step ?? "1"}
                  min={a.min != null ? String(a.min) : ""} max={a.max != null ? String(a.max) : ""} onchange={(e) => a.set(e.currentTarget.value)} /></label>
            {/if}
          {/each}
          {#if note}<p class="note">{note}</p>{/if}
        </form>
      </div>
    </Pop>
  {/if}
</div>
