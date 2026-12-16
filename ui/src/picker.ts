// Grouping for the model and hardware pickers (kit.ts): hardware by vendor and generation, models by family.
import { t } from "./i18n.ts";

// Hardware groups, "vendor · generation", in display order. Matched on the record id.
const GENERATIONS: [RegExp, string][] = [
  ...["50[5-9]0", "40[5-9]0", "30[5-9]0", "20[678]0"].map((n): [RegExp, string] => [new RegExp(`^nvidia-rtx-${n}`), `NVIDIA · GeForce RTX ${n.slice(0, 2)}`]),
  [/^nvidia-gtx-16/, "NVIDIA · GeForce GTX 16"], [/^nvidia-gtx-10/, "NVIDIA · GeForce GTX 10"],
  [/^nvidia-rtx-pro-/, "NVIDIA · RTX PRO Blackwell"], [/^nvidia-rtx-\d+-ada/, "NVIDIA · Workstation Ada"],
  [/^nvidia-rtx-a\d/, "NVIDIA · Workstation Ampere"], [/^nvidia-(quadro|titan)-/, "NVIDIA · Workstation Turing"],
  [/^nvidia-(b200|gb200|gb10)/, "NVIDIA · Datacenter Blackwell"], [/^nvidia-h[12]00/, "NVIDIA · Datacenter Hopper"],
  [/^nvidia-l4/, "NVIDIA · Datacenter Ada"], [/^nvidia-a(10|16|30|40|100)(-|$)/, "NVIDIA · Datacenter Ampere"],
  [/^nvidia-t4/, "NVIDIA · Datacenter Turing"], [/^nvidia-v100/, "NVIDIA · Datacenter Volta"], [/^nvidia-p(40|100)/, "NVIDIA · Datacenter Pascal"],
  [/^amd-instinct/, "AMD · Instinct"],
  ...["9", "7", "6"].map((n): [RegExp, string] => [new RegExp(`^amd-rx-${n}`), `AMD · Radeon RX ${n}000`]),
  ...["5", "4", "3", "2", "1"].map((n): [RegExp, string] => [new RegExp(`^apple-m${n}-`), `Apple · M${n}`]),
];
const rank = (id: string) => { const i = GENERATIONS.findIndex(([re]) => re.test(id)); return i < 0 ? GENERATIONS.length : i; };
export const hwGroup = (id: string) => GENERATIONS[rank(id)]?.[1] ?? t("Khác", "Other");
// Group order first, then the bigger model number first (5090 before 5080).
export const byGeneration = (a: { id: string }, b: { id: string }) => rank(a.id) - rank(b.id) || b.id.localeCompare(a.id, "en", { numeric: true });

// Display family of a Hugging Face model id. Known families first; otherwise the repo name up to its first size / variant token.
const FAMILIES: [RegExp, string][] = [
  [/^qwen4/i, "Qwen4"], [/^qwen3-coder/i, "Qwen3-Coder"], [/^qwen3\.(\d+)/i, "Qwen3.$1"], [/^qwen3(guard)?-/i, "Qwen3"], 
  [/^gemma-?4/i, "Gemma 4"], [/^deepseek-v4/i, "DeepSeek V4"], [/^olmo|^olmicro/i, "OLMo"], [/^granite/i, "Granite"],
  [/nemotron/i, "Nemotron"], [/^aion/i, "Aion"], [/^asta|^dr-tulu/i, "Ai2 research"],
];
export function familyOf(id: string): string {
  const name = id.split("/").pop() ?? id;
  for (const [re, label] of FAMILIES) { const m = name.match(re); if (m) return label.replace("$1", m[1] ?? ""); }
  return /^qwen\//i.test(id) ? t("Qwen (khác)", "Qwen (other)") : name.split("-")[0];
}

export function groupOpts<T>(items: T[], key: (t: T) => string): Map<string, T[]> {
  const m = new Map<string, T[]>();
  for (const it of items) m.set(key(it), [...(m.get(key(it)) ?? []), it]);
  return [...m].sort(([a], [b]) => a.localeCompare(b)).reduce((acc, [k, v]) => acc.set(k, v), new Map<string, T[]>());
}
