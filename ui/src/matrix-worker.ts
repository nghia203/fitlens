// Separate worker for view 3 so the shared worker.ts stays untouched. Same engine, one fitMemory per grid cell
// (on n identical GPUs, fitOnGpus: the sum and each GPU of llama.cpp's layer split).
import type { FitInput } from "../../engine/src/fit.ts";
import { fitOnGpus } from "./gpugrid.ts";
import { KV_BYTES } from "../../engine/src/memory.ts";

self.onmessage = (e: MessageEvent<{ id: number; inputs?: FitInput[]; n?: number }>) => {
  const { id, inputs, n = 1 } = e.data;
  try {
    // No inputs = handshake: the KV dtypes the engine knows.
    self.postMessage(inputs ? { id, results: inputs.map((i) => fitOnGpus(i, n).fit) } : { id, kvDtypes: Object.keys(KV_BYTES) });
  } catch (err) {
    self.postMessage({ id, error: (err as Error).message });
  }
};
