// Multi-GPU layer split and CPU offload, as llama.cpp does it (--split-mode layer, -ngl, -ts).
// Source: llama.cpp 1579b02 src/llama-model.cpp L1894-1953 (layer -> device) and
// src/llama-kv-cache.cpp L214-218 (a layer's KV cache lives on that layer's device when offloaded).
import { EngineError, layerMemory, type IndexerDtype, type KvDtype, type LayerMemory, type ModelShape } from "./memory.ts";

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

// KV and recurrent state per device. Weights per device need per-layer parameter counts, which model profiles do not have yet.
export function deviceMemory(
  m: ModelShape,
  nGpuLayers: number,
  tensorSplit: number[],
  contextTokens: number,
  sequences = 1,
  kvDtype: KvDtype = "f16",
  indexerDtype: IndexerDtype = kvDtype,
): DeviceMemory[] {
  const split = splitLayers(m.num_hidden_layers, nGpuLayers, tensorSplit);
  const mem: LayerMemory[] = layerMemory(m, contextTokens, sequences, kvDtype, indexerDtype);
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
