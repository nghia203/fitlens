<!-- Combobox + listbox: search, optional tabs, a pinned group, groups, a verdict badge per option. Same classes as ui/src/kit.ts picker. -->
<script lang="ts">
  import Icon from "./Icon.svelte";
  import Badge from "./Badge.svelte";
  import type { PickItem, Verdict } from "./core.ts";
  type Item = Omit<PickItem, "badge"> & { verdict?: () => Verdict | null };
  let { label, items, value, onpick, placeholder, cls = "", f, mono = false, tabs, pinned, sheetTitle, sheetSub }: {
    label: string; f?: string; items: Item[]; value: string; onpick: (id: string) => void; placeholder: string; cls?: string; mono?: boolean;
    tabs?: { id: string; label: string; test: (it: PickItem) => boolean }[]; pinned?: { label: string; ids: string[] }; sheetTitle?: string; sheetSub?: string;
  } = $props();

  const uid = `pick-${Math.random().toString(36).slice(2, 8)}`;
  let open = $state(false), query = $state(""), tab = $state(""), active = $state(0);
  let wrap: HTMLDivElement, btn: HTMLButtonElement, input = $state<HTMLInputElement>();
  const cur = $derived(items.find((i) => i.id === value) ?? items[0]);

  const groups = $derived.by(() => {
    const words = query.toLowerCase().split(/\s+/).filter(Boolean);
    const t = tabs?.find((x) => x.id === tab);
    const shown = items.filter((it) => (!t || t.test(it as PickItem)) && words.every((w) => `${it.main} ${it.meta} ${it.group} ${it.keywords ?? ""}`.toLowerCase().includes(w)));
    const g = new Map<string, Item[]>();
    if (pinned && !words.length) {
      const p = shown.filter((it) => pinned.ids.includes(it.id)).sort((a, z) => pinned.ids.indexOf(a.id) - pinned.ids.indexOf(z.id));
      if (p.length) g.set(pinned.label, p);
    }
    for (const it of shown) if (!(pinned && !words.length && pinned.ids.includes(it.id))) g.set(it.group, [...(g.get(it.group) ?? []), it]);
    return [...g];
  });
  const flat = $derived(groups.flatMap(([, its]) => its));

  function show() {
    open = true; query = ""; tab = tabs?.[0]?.id ?? "";
    active = Math.max(0, flat.findIndex((x) => x.id === value));
    queueMicrotask(() => { input?.focus({ preventScroll: true }); document.getElementById(`${uid}-${active}`)?.scrollIntoView({ block: "center" }); });
  }
  function close(refocus = false) { open = false; if (refocus) btn.focus(); }
  function pick(id: string) { close(true); if (id !== value) onpick(id); }
  function keys(e: KeyboardEvent) {
    if (e.key === "ArrowDown" || e.key === "ArrowUp") {
      e.preventDefault();
      active = (active + (e.key === "ArrowDown" ? 1 : -1) + flat.length) % Math.max(1, flat.length);
      queueMicrotask(() => document.getElementById(`${uid}-${active}`)?.scrollIntoView({ block: "nearest" }));
    } else if (e.key === "Enter" && flat[active]) { e.preventDefault(); pick(flat[active].id); }
    else if (e.key === "Escape") { e.stopPropagation(); close(true); }
  }
  // Outside pointer closes; added after the opening click has passed.
  $effect(() => {
    if (!open) return;
    const outside = (e: Event) => { if (!wrap.contains(e.target as Node)) close(); };
    const t = setTimeout(() => document.addEventListener("pointerdown", outside, true));
    return () => { clearTimeout(t); document.removeEventListener("pointerdown", outside, true); };
  });
  const tabCount = (t: { test: (it: PickItem) => boolean }) => items.filter((it) => t.test(it as PickItem)).length;
</script>

<div class="field {cls}" data-f={f} bind:this={wrap}>
  <span class="field-label">{label}</span>
  <button type="button" class="picker" bind:this={btn} aria-haspopup="listbox" aria-expanded={open} aria-label="{label}: {cur?.main}" onclick={() => (open ? close() : show())}>
    <span class="picker-logo" aria-hidden="true">{#if cur?.ic}<Icon name={cur.ic} />{:else}{cur?.logo ?? ""}{/if}</span>
    <span class="picker-text"><span class="picker-main" class:mono>{cur?.main ?? ""}</span><span class="picker-meta">{cur?.meta ?? ""}</span></span>
    <span class="chev"><Icon name="chevron-down" /></span>
  </button>
  {#if open}
    <div class="scrim m-only" aria-hidden="true" onclick={() => close()}></div>
    <div class="pop">
      <div class="pop-head">
        <div class="sheet-title"><div><div class="t-h3">{sheetTitle ?? label}</div>{#if sheetSub}<div class="t-small c-secondary">{sheetSub}</div>{/if}</div>
          <button type="button" class="btn icon" title="Đóng" aria-label="Đóng" onclick={() => close(true)}><Icon name="x" /></button></div>
        <div class="pop-search"><Icon name="search" />
          <input type="search" {placeholder} role="combobox" aria-controls={uid} aria-expanded="true" aria-autocomplete="list" autocomplete="off"
            aria-activedescendant={flat.length ? `${uid}-${active}` : ""} bind:this={input} bind:value={query} oninput={() => (active = 0)} onkeydown={keys} /></div>
        {#if tabs}
          <div class="pop-tabs" role="tablist">
            {#each tabs as t (t.id)}<button type="button" role="tab" aria-selected={t.id === tab} onclick={() => { tab = t.id; active = 0; }}>{t.label} {tabCount(t)}</button>{/each}
          </div>
        {/if}
      </div>
      <div class="pop-list" id={uid} role="listbox" aria-label={label}>
        {#each groups as [g, its] (g)}
          <div class="pop-group field-label">{g}</div>
          {#each its as it (it.id)}
            {@const k = flat.indexOf(it)}
            <button type="button" role="option" id="{uid}-{k}" class="opt" class:active={k === active} tabindex="-1" aria-selected={it.id === value} onclick={() => pick(it.id)}>
              <span class="picker-logo" aria-hidden="true">{#if it.ic}<Icon name={it.ic} />{:else}{it.logo ?? ""}{/if}</span>
              <span class="picker-text"><span class="picker-main" class:mono>{it.main}</span><span class="picker-meta">{it.meta ?? ""}</span></span>
              {#if it.verdict}{@const v = it.verdict()}{#if v}<Badge {v} />{/if}{/if}
              {#if it.id === value}<Icon name="check" cls="opt-check" />{/if}
            </button>
          {/each}
        {:else}
          <div class="pop-empty">Không tìm thấy “{query}”. Thử tên ngắn hơn, ví dụ “4090” hoặc “qwen 35b”.</div>
        {/each}
      </div>
    </div>
  {/if}
</div>
