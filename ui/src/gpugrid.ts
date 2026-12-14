// View 5 "Chia nhiều GPU hoặc offload thế nào?": pure view-model. Layer placement and per-device KV come from
// engine/src/split.ts, capacity from engine/src/fit.ts; buildGrid runs in the worker, the rest only formats.
import { fitMemory, type FitInput } from "../../engine/src/fit.ts";
import { asRange, errFor, LLAMA_DEFAULT_N_UBATCH, sumRanges, weightParams, weightsBytes, type Part, type Range } from "../../engine/src/memory.ts";
import { deviceMemory, deviceWeights, type Device } from "../../engine/src/split.ts";
import { field, fmt, memoryDetails, OVERHEAD, recurrentLayers, relErrInput, shapeOf, UNVERIFIED, type Detail, type Input, type Source, type UiData, type Unit } from "./fitbar.ts";
import { fmtSpan, type LayerConfig } from "./layers.ts";

export const TITLE = "Chia nhiều GPU hoặc offload thế nào?";
export const NO_DEVICE_WEIGHTS = "Chưa có trọng số theo thiết bị: hồ sơ model thiếu params_per_layer / params_embedding / params_output / tie_word_embeddings, nên không chia và không ước đoán.";
const LAYER_FIELDS = ["params_per_layer", "params_embedding", "params_output", "tie_word_embeddings"];

// The llama.cpp code engine/src/split.ts follows (same pins as data/golden/formula-split-layer-kv-*.json).
const SPLIT_SOURCE: Source = { url: "https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-model.cpp#L1894-L1953", retrieved_at: "2026-12-07" };
const KV_SOURCE: Source = { url: "https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0/src/llama-kv-cache.cpp#L214-L218", retrieved_at: "2026-12-07" };

// gpus: hardware ids, repeats allowed. ts: llama.cpp -ts, null = proportional to each GPU's memory_gb. ram: GB, null = not given.
export interface GridConfig extends LayerConfig { gpus: string[]; ts: number[] | null; ngl: number; ram: number | null }
export interface GridInput {
  fit: Omit<FitInput, "memoryGb" | "gpuMemoryFraction">;
  gpus: { memoryGb: number; gpuMemoryFraction?: number }[];
  ramGb: number | null;
  nGpuLayers: number;
  tensorSplit: number[];
}
// known = weights (when the profile has per-layer sizes) + KV + recurrent; overhead is not modelled in any view.
// no_fit: known is over capacity even at its low end; tight: capacity inside known's range; fits: under it;
// open: KV fits but weights per device are unknown so "fits" cannot be claimed; no_capacity: RAM not given.
export type DeviceVerdict = "no_fit" | "tight" | "fits" | "open" | "no_capacity";
export interface Cell { device: Device; layers: number[]; hasOutput: boolean; weights: Range | null; kv: Range; recurrent: Range | null; known: Range; capacity: number | null; verdict: DeviceVerdict }
export interface GridResult { cells: Cell[]; weights: Range; scaleMax: number }

export function buildGrid(i: GridInput): GridResult {
  const range = (v: number, part: Part) => asRange(v, errFor(i.fit.relErr, part));
  const capacity = (memoryGb: number, gpuMemoryFraction?: number) => fitMemory({ ...i.fit, memoryGb, gpuMemoryFraction }).capacityBytes;
  const w = deviceWeights(i.fit.model, i.nGpuLayers, i.tensorSplit, i.fit.weightBpw);
  const cells = deviceMemory(i.fit.model, i.nGpuLayers, i.tensorSplit, i.fit.contextTokens, i.fit.sequences, i.fit.kvDtype, i.fit.kvDtype, i.fit.nUbatch, i.fit.swaFull, i.fit.kvUnified).map((d, k): Cell => {
    const cap = d.device === "cpu" ? (i.ramGb ? capacity(i.ramGb) : null) : capacity(i.gpus[d.device].memoryGb, i.gpus[d.device].gpuMemoryFraction);
    const wb = w ? w[k].weights_bytes : null; // same device order as deviceMemory
    const weights = wb == null ? null : range(wb, "weights");
    const kv = range(d.kv_cache_bytes, "kv");
    const recurrent = d.recurrent_state_bytes == null ? null : range(d.recurrent_state_bytes, "recurrent");
    const known = sumRanges([weights, kv, recurrent].filter((x): x is Range => !!x));
    const verdict: DeviceVerdict = cap == null ? "no_capacity" : known.low > cap ? "no_fit" : known.high > cap ? "tight" : wb == null ? "open" : "fits";
    return { device: d.device, layers: d.layers, hasOutput: d.has_output, weights, kv,
      recurrent, known, capacity: cap, verdict };
  });
  return { cells, weights: range(weightsBytes(weightParams(i.fit.model), i.fit.weightBpw), "weights"),
    scaleMax: Math.max(...cells.map((c) => Math.max(c.capacity ?? 0, c.known.high))) };
}

export function tensorSplit(d: UiData, c: GridConfig): number[] {
  return c.ts?.length === c.gpus.length ? c.ts : c.gpus.map((id) => d.hardware.find((h) => h.id === id)!.fields.memory_gb.value as number);
}

export function gridInput(d: UiData, c: GridConfig): GridInput {
  const m = d.models.find((x) => x.id === c.model);
  const q = d.quants.find((x) => x.id === c.quant);
  const hw = c.gpus.map((id) => d.hardware.find((h) => h.id === id));
  if (!m || !q || !hw.length || hw.some((h) => !h)) throw new Error("cấu hình không có trong dữ liệu");
  return {
    fit: { model: shapeOf(m), weightBpw: q.entry.value as number, kvDtype: c.kv, contextTokens: c.ctx, sequences: c.seq, nUbatch: c.ub ?? LLAMA_DEFAULT_N_UBATCH, swaFull: c.swa, kvUnified: c.nku ? false : undefined, relErr: d.relErr.value },
    gpus: hw.map((h) => ({ memoryGb: h!.fields.memory_gb.value as number, gpuMemoryFraction: h!.fields.gpu_memory_fraction_default?.value as number | undefined })),
    ramGb: c.ram, nGpuLayers: c.ngl, tensorSplit: tensorSplit(d, c),
  };
}

export const deviceName = (d: UiData, c: GridConfig, dev: Device): string => {
  if (dev === "cpu") return "CPU / RAM";
  const h = d.hardware.find((x) => x.id === c.gpus[dev])!;
  return `GPU ${dev}: ${h.name}${h.status === "provisional" ? ` (${UNVERIFIED})` : ""}`;
};

// [0,1,2,5] -> "0–2, 5"
export function spans(xs: number[]): string {
  const out: string[] = [];
  for (let k = 0; k < xs.length; k++) {
    let j = k;
    while (j + 1 < xs.length && xs[j + 1] === xs[j] + 1) j++;
    out.push(j === k ? `${xs[k]}` : `${xs[k]}–${xs[j]}`);
    k = j;
  }
  return out.join(", ");
}

export const VERDICT_TEXT: Record<DeviceVerdict, string> = {
  no_fit: "Tràn — phần đã tính vượt dung lượng, kể cả ở cận dưới",
  tight: "Có thể tràn — dung lượng nằm trong khoảng sai số",
  fits: "Vừa (chưa tính overhead)",
  open: "KV vừa; chưa kết luận vì chưa có trọng số theo thiết bị và overhead",
  no_capacity: "Chưa nhập dung lượng RAM",
};

export interface CellText { name: string; layers: string; weights: string; kv: string; recurrent: string | null; overhead: string; capacity: string; verdict: string }
export function cellText(d: UiData, c: GridConfig, cell: Cell, unit: Unit): CellText {
  const n = cell.layers.length;
  const layers = n === 0 && !cell.hasOutput ? "Không có layer nào"
    : `${n} layer${n ? ` (${spans(cell.layers)})` : ""}${cell.hasOutput ? " + layer output" : ""}`;
  const linear = recurrentLayers(d.models.find((m) => m.id === c.model)!);
  return {
    name: deviceName(d, c, cell.device),
    layers,
    weights: cell.weights ? fmtSpan(cell.weights, unit) : "chưa có theo thiết bị",
    kv: fmtSpan(cell.kv, unit),
    recurrent: !linear ? null : cell.recurrent ? fmtSpan(cell.recurrent, unit) : `chưa có (hồ sơ model thiếu kích thước ${linear === "mamba" ? "Mamba2" : "linear_*"})`,
    overhead: "chưa mô hình hoá",
    capacity: cell.capacity == null ? "chưa nhập" : fmt(cell.capacity, unit),
    verdict: VERDICT_TEXT[cell.verdict],
  };
}

export type PartKey = "layers" | "weights" | "kv" | "recurrent" | "overhead" | "capacity";
export function cellDetails(d: UiData, c: GridConfig, g: GridResult, idx: number, unit: Unit): Record<PartKey, Detail> {
  const m = d.models.find((x) => x.id === c.model)!;
  const cell = g.cells[idx];
  const t = cellText(d, c, cell, unit);
  const total = memoryDetails(d, c, cell.recurrent != null);
  const ts = tensorSplit(d, c);
  const run: Input[] = [
    { name: "n_gpu_layers (-ngl)", value: String(c.ngl), note: "Layer output tính vào ngl, nên ngl = num_hidden_layers vẫn để layer 0 ở CPU." },
    { name: "tensor_split (-ts)", value: ts.join(", "), note: c.ts?.length === c.gpus.length ? "người dùng nhập"
      : "Mặc định của llama.cpp là bộ nhớ còn trống của từng GPU; ở đây lấy memory_gb của từng GPU, thực tế còn trống sẽ ít hơn." },
  ];
  const own = (x: Detail): Detail => ({ ...x, formula: x.formula.replace("Σ_layer", "Σ_{layer trên thiết bị}") });
  const capInputs = cell.device === "cpu"
    ? (c.ram ? [{ name: "ram_gb", value: `${c.ram} GB`, note: "người dùng nhập" }] : [])
    : (() => { const h = d.hardware.find((x) => x.id === c.gpus[cell.device as number])!;
      return [field(h, "memory_gb"), field(h, "gpu_memory_fraction_default")].filter((x): x is Input => !!x); })();
  return {
    layers: {
      title: `${t.name}: ${t.layers}`,
      formula: "start = max(n_layer + 1 − ngl, 0); act = min(ngl, n_layer + 1); layer il < start → CPU; còn lại → GPU = upper_bound(splits, (il − start) / act), splits = tổng tích luỹ tensor_split / Σ tensor_split (float32); layer output là il = n_layer",
      inputs: [field(m, "num_hidden_layers"), ...run, { name: "llama.cpp --split-mode layer", value: "1579b02", sources: [SPLIT_SOURCE] }].filter((x): x is Input => !!x),
      note: "Embedding đầu vào luôn ở CPU.",
    },
    weights: !cell.weights
      ? { ...total.weights, title: `Trọng số: ${t.weights}. Tổng cả model: ${fmtSpan(g.weights, unit)}`,
        note: [NO_DEVICE_WEIGHTS, total.weights.note].filter(Boolean).join(" ") }
      : { title: `Trọng số trên ${t.name}: ${t.weights}. Tổng cả model: ${fmtSpan(g.weights, unit)}`,
        formula: "bytes = (embedding + params_embedding_per_layer nếu là CPU + Σ params_per_layer[il] của layer trên thiết bị + params_output nếu giữ layer output, cộng embedding nếu tied và output ở GPU) × bpw / 8",
        inputs: [...[...LAYER_FIELDS, "params_embedding_per_layer"].map((f) => field(m, f)), ...total.weights.inputs.filter((x) => !/^params_(total|language)$/.test(x.name)), ...run,
          { name: "llama.cpp --split-mode layer", value: "1579b02", sources: [SPLIT_SOURCE] }].filter((x): x is Input => !!x),
        note: "Embedding đầu vào luôn ở CPU, kể cả bảng Per-Layer Embeddings của Gemma 4 (params_embedding_per_layer; llama.cpp đọc lười từ đĩa khi > 4 GiB và không bao giờ nhân bản bảng này). Model tied có output trên GPU thì llama.cpp nạp thêm một bản embedding lên GPU đó, nên tổng các thiết bị lớn hơn trọng số cả model. bpw là trung bình toàn model, áp cho từng layer; quant trộn kiểu (vd. Q4_K_M) có thể lệch ở thiết bị giữ embedding/output." },
    kv: { ...own(total.kv), title: `KV cache trên ${t.name}: ${t.kv}`,
      inputs: [...total.kv.inputs, ...run, { name: "KV đặt theo layer", value: "llama.cpp 1579b02", sources: [KV_SOURCE] }],
      note: "KV của một layer nằm trên thiết bị giữ layer đó." },
    recurrent: { ...own(total.recurrent), formula: total.recurrent.formula.replace(/n_layer_(linear|mamba)/, "$&_trên_thiết_bị"),
      title: `Trạng thái hồi quy trên ${t.name}: ${t.recurrent ?? "không có"}`, inputs: [...total.recurrent.inputs, ...run] },
    overhead: OVERHEAD,
    capacity: {
      title: `Dung lượng ${t.name}: ${t.capacity}`,
      formula: cell.device === "cpu" ? "capacity = ram_gb × 1e9" : "capacity = memory_gb × 1e9 × gpu_memory_fraction_default (nếu có)",
      inputs: [...capInputs, relErrInput(d)],
      note: `${t.verdict}. Phần so với dung lượng gồm ${cell.weights ? "trọng số, " : ""}KV và trạng thái hồi quy (chưa có overhead): ${fmtSpan(cell.known, unit)}.`,
    },
  };
}

export function isUnverified(d: UiData, c: GridConfig): boolean {
  const m = d.models.find((x) => x.id === c.model)!;
  const q = d.quants.find((x) => x.id === c.quant)!;
  const hw = c.gpus.map((id) => d.hardware.find((h) => h.id === id)!);
  return [m.status, q.entry.status, ...Object.values(m.fields).map((f) => f.status),
    ...hw.flatMap((h) => [h.status, h.fields.memory_gb.status, h.fields.gpu_memory_fraction_default?.status])].includes("provisional");
}

export function summary(d: UiData, c: GridConfig, g: GridResult, unit: Unit): string {
  const names = (v: DeviceVerdict) => g.cells.filter((x) => x.verdict === v).map((x) => deviceName(d, c, x.device)).join("; ");
  const parts = [names("no_fit") && `Tràn: ${names("no_fit")}`, names("tight") && `Có thể tràn: ${names("tight")}`].filter(Boolean);
  const head = parts.length ? parts.join(". ")
    : g.cells.every((x) => x.weights) ? (g.cells.some((x) => x.verdict === "no_capacity")
      ? "Các GPU đều vừa; chưa nhập RAM" : "Mọi thiết bị đều vừa")
    : "KV không làm tràn thiết bị nào; thiếu trọng số theo layer để kết luận";
  return `${head}. Trọng số: ${fmtSpan(g.weights, unit)}${isUnverified(d, c) ? ` — dùng dữ liệu ${UNVERIFIED}` : ""}`;
}

