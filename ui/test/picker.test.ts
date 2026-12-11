import { test } from "node:test";
import assert from "node:assert/strict";
import { readdirSync } from "node:fs";
import { byGeneration, familyOf, groupOpts, hwGroup } from "../src/picker.ts";

test("model ids fall into their family", () => {
  const f = (id: string) => familyOf(id);
  assert.equal(f("Qwen/Qwen3.5-122B-A10B"), "Qwen3.5");
  assert.equal(f("Qwen/Qwen3.6-27B"), "Qwen3.6");
  assert.equal(f("Qwen/Qwen3-Coder-Next-FP8"), "Qwen3-Coder");
  assert.equal(f("Qwen/Qwen3-14B-AWQ"), "Qwen3");
  assert.equal(f("Qwen/Qwen4-35B-A3B"), "Qwen4");
  assert.equal(f("Qwen/Qwen4-35B-A3B-FP8"), "Qwen4");
  assert.equal(f("Qwen/WebWorld-8B"), "Qwen (khác)");
  assert.equal(f("google/gemma-4-31B-it"), "Gemma 4");
  assert.equal(f("nvidia/Gemma-4-26B-A4B-NVFP4"), "Gemma 4");
  assert.equal(f("deepseek-ai/DeepSeek-V4-Pro-0813"), "DeepSeek V4");
  assert.equal(f("allenai/Olmo-3.1-32B-Think"), "OLMo");
  assert.equal(f("ibm-granite/granite-4.2-8b-fp8"), "Granite");
  assert.equal(f("nvidia/NVIDIA-Nemotron-3.5-Bolt-E4B-BF16"), "Nemotron");
  assert.equal(f("someone/Unknown-7B"), "Unknown");
});

test("groups are sorted and keep every option", () => {
  const g = groupOpts([{ v: "b" }, { v: "c" }, { v: "a" }, { v: "b" }], (o) => o.v);
  assert.deepEqual([...g.keys()], ["a", "b", "c"]);
  assert.equal(g.get("b")!.length, 2);
});

test("every hardware record has a generation", () => {
  const ids = readdirSync(new URL("../../data/hardware/", import.meta.url)).map((f) => f.replace(/\.json$/, ""));
  assert.deepEqual(ids.filter((id) => hwGroup(id) === "Khác" && !id.startsWith("azure-")), []);
  assert.equal(hwGroup("nvidia-rtx-5000-ada"), "NVIDIA · Workstation Ada");
  assert.equal(hwGroup("nvidia-rtx-5090"), "NVIDIA · GeForce RTX 50");
  assert.equal(hwGroup("nvidia-l40s"), "NVIDIA · Datacenter Ada");
  const sorted = ["amd-rx-7900-xt", "nvidia-rtx-4090", "nvidia-rtx-5080", "nvidia-rtx-5090"].map((id) => ({ id })).sort(byGeneration).map((x) => x.id);
  assert.deepEqual(sorted, ["nvidia-rtx-5090", "nvidia-rtx-5080", "nvidia-rtx-4090", "amd-rx-7900-xt"]);
});
