import { test } from "node:test";
import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { join, dirname } from "node:path";
import { fileURLToPath } from "node:url";
import { kvCacheBytes, weightsBytes, decodeUpperBoundTps, EngineError } from "../src/memory.ts";

const here = dirname(fileURLToPath(import.meta.url));
const goldenDir = join(here, "..", "..", "data", "golden");

// Every verified formula case in data/golden must pass.
for (const file of readdirSync(goldenDir).filter((f) => f.endsWith(".json"))) {
  const c = JSON.parse(readFileSync(join(goldenDir, file), "utf8"));
  if (c.kind !== "formula" || c.status !== "verified") continue;
  test(`golden ${c.id}`, () => {
    const got = kvCacheBytes(c.input.model, c.input.context_tokens, c.input.sequences ?? 1, c.input.kv_dtype ?? "f16");
    const errPct = (Math.abs(got - c.expected.value) / c.expected.value) * 100;
    assert.ok(errPct <= c.tolerance_pct, `${c.id}: got ${got}, expected ${c.expected.value} (${errPct.toFixed(4)}%)`);
  });
}

test("head_dim is never inferred", () => {
  assert.throws(
    () => kvCacheBytes({ attention: "gqa", num_hidden_layers: 2, num_attention_heads: 8, num_key_value_heads: 2 }, 128),
    EngineError,
  );
});

test("weights: Q4_K_M on 8B params", () => {
  // 8e9 * 4.8944 / 8 bytes
  assert.equal(weightsBytes(8e9, 4.8944), 4.8944e9);
});

test("decode upper bound is bandwidth / bytes per token", () => {
  assert.equal(decodeUpperBoundTps(4e9, 0, 800), 200);
});
