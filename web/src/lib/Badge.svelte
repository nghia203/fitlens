<!-- Verdict badge (fits / tight / no fit), "accent" with a text, or the "unverified data" badge. -->
<script lang="ts">
  import Icon from "./Icon.svelte";
  import { vcls, verdictLabel, type Verdict } from "./core.ts";
  let { v, text }: { v: Verdict | string; text?: string } = $props();
  const ICON = { fits: "check", tight: "equal-approximately", nofit: "x" } as const;
</script>
{#if v === "accent"}<span class="badge accent">{text ?? ""}</span>
{:else if v === "unverified"}<span class="badge" title="Có đầu vào chưa có số đo thật hoặc chưa qua kiểm chứng"><Icon name="info" size={12} />Dữ liệu chưa xác minh</span>
{:else}<span class="badge {vcls(v)}"><Icon name={ICON[vcls(v)]} size={12} />{text ?? verdictLabel(v)}</span>{/if}
