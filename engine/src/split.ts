// Multi-GPU layer split and CPU offload, as llama.cpp does it (--split-mode layer, -ngl, -ts).
// Source: llama.cpp 1579b02 src/llama-model.cpp L1894-1953 (layer -> device) and
// src/llama-kv-cache.cpp L214-218 (a layer's KV cache lives on that layer's device when offloaded).
import { EngineError, layerMemory, weightParams, type IndexerDtype, type KvDtype, type LayerMemory, type ModelShape } from "./memory.ts";

export type Device = "cpu" | number; // number = GPU index

export interface LayerSplit {
  layers: Device[]; // device of each repeating layer
  output: Device; // output layer (final norm + lm_head)
}

// tensorSplit: per-GPU proportions (llama.cpp -ts); llama.cpp's default is each GPU's free memory.
// The input embedding always stays on the CPU (not returned).
// shortcut: nLayers = num_hidden_layers; a GGUF that kept MTP layers counts them in n_layer_all too, upgrade when view 5 offers include_mtp.
export function splitLayers(nLayers: number, nGpuLayers: number, tensorSplit: number[]): LayerSplit {
  if (!(nLayers > 0) || !(nGpuLayers >= 0)) throw new EngineError("nLayers must be > 0 and nGpuLayers >= 0");
  if (!tensorSplit.length || tensorSplit.some((x) => !(x >= 0))) throw new EngineError("tensorSplit needs one non-negative value per GPU");
  const f = Math.fround; // llama.cpp computes split points in float32; boundaries depend on it
  const n = tensorSplit.length;
  const points: number[] = [];
  let sum = f(0);
  for (const x of tensorSplit) points.push((sum = f(sum + f(x))));
  const splits = points.map((p, i) => (sum !== 0 ? f(p / sum) : f((i + 1) / n)));
  const start = Math.max(nLayers + 1 - nGpuLayers, 0);
  const act = Math.min(nGpuLayers, nLayers + 1);
  const device = (il: number): Device => {
    if (il < start || il - start >= act) return "cpu";
    const x = f((il - start) / act);
    const gpu = splits.findIndex((s) => s > x); // std::upper_bound
    return gpu === -1 ? n - 1 : gpu; // unreachable: x < 1 and the last split point is exactly 1
  };
  return { layers: Array.from({ length: nLayers }, (_, il) => device(il)), output: device(nLayers) };
}

export interface DeviceMemory {
  device: Device;
  layers: number[]; // indices of repeating layers on this device
  has_output: boolean;
  kv_cache_bytes: number;
  // null when the profile lacks the Gated DeltaNet sizes and this device holds a linear layer.
  recurrent_state_bytes: number | null;
}

// KV and recurrent state per device. Weights per device: deviceWeights.
export function deviceMemory(
  m: ModelShape,
  nGpuLayers: number,
  tensorSplit: number[],
  contextTokens: number,
  sequences = 1,
  kvDtype: KvDtype = "f16",
  indexerDtype: IndexerDtype = kvDtype,
  nUbatch?: number,
  swaFull = false,
  kvUnified = true,
): DeviceMemory[] {
  const split = splitLayers(m.num_hidden_layers, nGpuLayers, tensorSplit);
  const mem: LayerMemory[] = layerMemory(m, contextTokens, sequences, kvDtype, indexerDtype, nUbatch, swaFull, kvUnified);
  const devices: Device[] = ["cpu", ...tensorSplit.map((_, i) => i)];
  return devices.map((device) => {
    const own = mem.filter((l) => split.layers[l.index] === device);
    return {
      device,
      layers: own.map((l) => l.index),
      has_output: split.output === device,
      kv_cache_bytes: own.reduce((s, l) => s + l.kv_cache_bytes, 0),
      recurrent_state_bytes: own.some((l) => l.recurrent_state_bytes == null) ? null : own.reduce((s, l) => s + (l.recurrent_state_bytes ?? 0), 0),
    };
  });
}

export interface DeviceWeights {
  device: Device;
  weights_bytes: number;
}

// Weight bytes per device, in the same device order as deviceMemory. null when the profile lacks
// params_per_layer / params_embedding / params_output / tie_word_embeddings: never split evenly.
// Placement (llama.cpp 1579b02): llama-model.cpp L1926-1953 (input layer on CPU, output = layer n_layer),
// llama-arch.cpp L987-1017 (token_embd = input; output, output_norm = output layer),
// llama-model-loader.cpp L1258-1264 and L1528-1534 (tied: token_embd loaded again on the output device,
// shared only within the same buffer type, i.e. when the output is on the CPU).
// shortcut: weightBpw is the whole-model average applied to every layer; mixed quants (Q4_K_M keeps some tensors
// at Q6_K) shift bytes between devices, upgrade with per-tensor GGUF types. MTP layers are not counted (see splitLayers).
export function deviceWeights(m: ModelShape, nGpuLayers: number, tensorSplit: number[], weightBpw: number): DeviceWeights[] | null {
  const { params_per_layer: per, params_embedding: emb, params_output: out, tie_word_embeddings: tied } = m;
  if (per == null || emb == null || out == null || tied == null) return null;
  if (!(weightBpw > 0)) throw new EngineError("bpw must be positive");
  if (per.length !== m.num_hidden_layers) throw new EngineError("params_per_layer length must equal num_hidden_layers");
  const ple = m.params_embedding_per_layer ?? 0; // llama.cpp c09e86b gemma4.cpp L66: input layer, CPU, not duplicated
  if (per.reduce((s, x) => s + x, 0) + emb + ple + out !== weightParams(m)) {
    throw new EngineError("params_per_layer + params_embedding (+ params_embedding_per_layer) + params_output must equal params_language (or params_total)");
  }
  const split = splitLayers(m.num_hidden_layers, nGpuLayers, tensorSplit);
  const devices: Device[] = ["cpu", ...tensorSplit.map((_, i) => i)];
  return devices.map((device) => {
    let p = device === "cpu" ? emb + ple : 0;
    per.forEach((x, il) => {
      if (split.layers[il] === device) p += x;
    });
    if (split.output === device) p += out + (tied && device !== "cpu" ? emb : 0);
    return { device, weights_bytes: (p * weightBpw) / 8 };
  });
}
