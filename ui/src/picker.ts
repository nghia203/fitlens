// Grouping for the model and hardware pickers (kit.ts): hardware by vendor, models by family.

const VENDOR: Record<string, string> = { nvidia: "NVIDIA", amd: "AMD", apple: "Apple Silicon", intel: "Intel" };
export const vendorGroup = (vendor = "") => VENDOR[vendor] ?? (vendor || "Khác");

// Display family of a Hugging Face model id. Known families first; otherwise the repo name up to its first size / variant token.
const FAMILIES: [RegExp, string][] = [
  [/^qwen4/i, "Qwen4"], [/^qwen3-coder/i, "Qwen3-Coder"], [/^qwen3\.(\d+)/i, "Qwen3.$1"], [/^qwen3(guard)?-/i, "Qwen3"], 
  [/^gemma-?4/i, "Gemma 4"], [/^deepseek-v4/i, "DeepSeek V4"], [/^olmo|^olmicro/i, "OLMo"], [/^granite/i, "Granite"],
  [/nemotron/i, "Nemotron"], [/^aion/i, "Aion"], [/^asta|^dr-tulu/i, "Ai2 research"],
];
export function familyOf(id: string): string {
  const name = id.split("/").pop() ?? id;
  for (const [re, label] of FAMILIES) { const m = name.match(re); if (m) return label.replace("$1", m[1] ?? ""); }
  return /^qwen\//i.test(id) ? "Qwen (khác)" : name.split("-")[0];
}

export function groupOpts<T>(items: T[], key: (t: T) => string): Map<string, T[]> {
  const m = new Map<string, T[]>();
  for (const it of items) m.set(key(it), [...(m.get(key(it)) ?? []), it]);
  return [...m].sort(([a], [b]) => a.localeCompare(b)).reduce((acc, [k, v]) => acc.set(k, v), new Map<string, T[]>());
}
