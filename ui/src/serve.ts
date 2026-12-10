// View 6 "Phục vụ được bao nhiêu người?": pure view-model. Every number comes from engine/src/concurrency.ts
// (vLLM paged KV pool); buildServe and vllmSupport run in the worker, the rest only formats.
import { simulateConcurrency, VLLM_DEFAULT_BLOCK_SIZE, type ConcurrencyInput, type ConcurrencyResult, type NotModelled } from "../../engine/src/concurrency.ts";
import { EngineError, type KvDtype, type Range } from "../../engine/src/memory.ts";
import { field, rangeText, relErrInput, shapeOf, UNVERIFIED, type Detail, type Input, type Source, type UiData, type Unit } from "./fitbar.ts";
import { fmtSpan } from "./layers.ts";

export const TITLE = "Phục vụ được bao nhiêu người?";
// engine/src/concurrency.ts VLLM_KV_DTYPES (the engine refuses the others for vLLM).
export const VLLM_KV: KvDtype[] = ["bf16", "f16", "fp8"];
// vLLM loads the checkpoint dtype. Only 16-bit is offered: GGUF bpw from data/quant are llama.cpp formats, not vLLM's.
// Checkpoint storage precision. bpw adds the per-group scales: FP8 block scales are negligible; INT4 AWQ/GPTQ group 128 adds an FP16 scale
// and packed zero per group (~0.25); NVFP4 adds one FP8 scale per 16 values (0.5).
export const WEIGHT_DTYPES = [
  { id: "bf16", label: "BF16 / FP16 (16 bpw, 2 byte mỗi tham số)", bpw: 16 },
  { id: "fp8", label: "FP8 (8 bpw, scale theo block)", bpw: 8 },
  { id: "int4", label: "INT4 AWQ / GPTQ, group 128 (~4.25 bpw gồm scale và zero)", bpw: 4.25 },
  { id: "nvfp4", label: "NVFP4 (4.5 bpw gồm scale FP8 mỗi 16 giá trị)", bpw: 4.5 },
];
export const WEIGHT_NOTE = "vLLM nạp đúng dtype của checkpoint: chọn mức khớp với checkpoint bạn chạy (model có đuôi FP8/AWQ/NVFP4 thường đã lượng tử hoá sẵn). bpw áp cho mọi tham số, trong khi checkpoint lượng tử hoá thường giữ embedding và lm_head ở 16 bit, nên với FP8/INT4/NVFP4 trọng số thực tế có thể lớn hơn số này một chút. Không dùng bpw của GGUF (llama.cpp) cho vLLM.";

export interface ServeConfig {
  model: string; hw: string; wdtype: string; kv: KvDtype;
  util: number | null; // null = data/runtimes/vllm.json default
  block: number; users: number; prompt: number; output: number;
}
export interface ServeInput { main: ConcurrencyInput; curveMax: number }
export interface CurvePoint { users: number; tps: Range }
export interface ServeResult {
  r: ConcurrencyResult;
  one: ConcurrencyResult; // same config with 1 user: tok/s before sharing
  curve: CurvePoint[]; // per-user tok/s over the number of users, sampled
  tpsError: string | null; // tok/s not computable (e.g. MoE without params_active)
}

const CURVE_POINTS = 120; // shortcut: sampled users, enough for a sparkline; per-user tok/s only changes with users served.

export function buildServe(i: ServeInput): ServeResult {
  let main = i.main;
  let tpsError: string | null = null;
  try {
    simulateConcurrency(main);
  } catch (e) {
    if (!(e instanceof EngineError) || main.bandwidthGBs == null || !/params_active/.test(e.message)) throw e;
    tpsError = e.message;
    main = { ...main, bandwidthGBs: undefined };
  }
  const run = (users: number) => simulateConcurrency({ ...main, users });
  const r = run(main.users);
  // The curve runs past the pool-full point (upper end of the range) so the drop and the flat part both show.
  const max = Math.max(i.curveMax, Math.floor(r.totalBlocks.high / r.blocksPerUser) + 1);
  const step = Math.max(1, Math.ceil(max / CURVE_POINTS));
  const xs = [...new Set([...Array.from({ length: Math.ceil(max / step) }, (_, k) => 1 + k * step), max])];
  return {
    r, one: run(1), tpsError,
    curve: main.bandwidthGBs == null ? [] : xs.map((users) => ({ users, tps: run(users).perUserTps! })),
  };
}

// Which shown models the vLLM pool model covers; runs every model once with a tiny config.
export function vllmSupport(d: UiData): { id: string; error: string | null }[] {
  return d.models.map((m) => {
    try {
      simulateConcurrency({ model: shapeOf(m), weightBpw: 16, kvDtype: "bf16", memoryGb: 1, gpuMemoryUtilization: 1,
        users: 1, promptTokens: 1, outputTokens: 0, relErr: 0 });
      return { id: m.id, error: null };
    } catch (e) {
      if (!(e instanceof EngineError)) throw e;
      return { id: m.id, error: errorText(e.message) };
    }
  });
}

const HYBRID = "vLLM cấp phát hybrid chưa được mô hình hoá cho model này";
const KIND_VI = { full: "full", sliding: "sliding", linear: "Gated DeltaNet" } as const;
// Hybrid models hold blocks in several KV cache groups (vLLM hybrid allocator); one group = the old formula.
export function perUserFormula(r: ConcurrencyResult): string {
  if (r.groups.length <= 1) return `blocks_per_user = ceil((prompt + output) / block_size) = ceil(${r.tokensPerUser} / ${r.blockSize}) = ${r.blocksPerUser}`;
  const parts = r.groups.map((g, k) => `nhóm ${k + 1} ${KIND_VI[g.kind]} (${g.layers} layer): ${g.blocksPerUser}`);
  return `blocks_per_user = tổng qua ${r.groups.length} nhóm KV của vLLM = ${parts.join(" + ")} = ${r.blocksPerUser}`
    + " (full: ceil(T / block_size); sliding: chỉ block trong cửa sổ; Gated DeltaNet: 1–2 block trạng thái)";
}

export function errorText(msg: string): string {
  const map: [RegExp, string][] = [
    [/sliding-window|linear-attention/, `${HYBRID} (có layer sliding-window hoặc linear attention)`],
    [/Mamba2 hybrid/, `${HYBRID} (có layer Mamba2)`],
    [/DSA indexer/, `${HYBRID} (có cache của DSA indexer)`],
    [/KV-shared/, `${HYBRID} (có layer dùng chung KV)`],
    [/Gated DeltaNet state needs torch_dtype/, "Hồ sơ model thiếu torch_dtype (hoặc mamba_ssm_dtype): chưa tính được kích thước trạng thái Gated DeltaNet trong vLLM"],
    [/different KV sizes/, `${HYBRID} (layer full và sliding có kích thước KV khác nhau)`],
    [/linear_\* sizes without/, "Hồ sơ model có kích thước linear_* nhưng thiếu layer_types: không biết layer nào là full attention"],
    [/fp8 MLA/, "Cache MLA fp8 của vLLM (fp8_ds_mla) chưa được mô hình hoá"],
    [/KV cache dtype must be/, `KV dtype này không dùng được với vLLM trong engine (chỉ ${VLLM_KV.join(", ")})`],
    [/params_total is required/, "Hồ sơ model thiếu params_total"],
    [/params_active/, "Model MoE thiếu params_active: chưa tính được tok/s"],
    [/bandwidth must be positive/, "Phần cứng chưa có băng thông bộ nhớ"],
    [/gpu_memory_utilization/, "gpu_memory_utilization phải nằm trong (0, 1]"],
    [/block_size/, "block_size phải là số nguyên dương"],
    [/prompt_tokens \+ output_tokens/, "Prompt + output phải có ít nhất 1 token"],
  ];
  return map.find(([re]) => re.test(msg))?.[1] ?? `Không tính được: ${msg}`;
}

export function defaultUtil(d: UiData): number | null {
  const v = d.vllm?.settings.gpu_memory_utilization_default?.value;
  return typeof v === "number" ? v : null;
}

export function serveInput(d: UiData, c: ServeConfig): ServeInput {
  const m = d.models.find((x) => x.id === c.model);
  const h = d.hardware.find((x) => x.id === c.hw);
  const w = WEIGHT_DTYPES.find((x) => x.id === c.wdtype);
  const util = c.util ?? defaultUtil(d);
  if (!m || !h || !w) throw new Error("cấu hình không có trong dữ liệu");
  if (util == null) throw new Error("chưa có gpu_memory_utilization mặc định của vLLM trong dữ liệu (data/runtimes/vllm.json)");
  const bw = h.fields.memory_bandwidth_gbs?.value;
  return {
    main: {
      model: shapeOf(m), weightBpw: w.bpw, kvDtype: c.kv, memoryGb: h.fields.memory_gb.value as number,
      gpuMemoryUtilization: util, blockSize: c.block, users: c.users, promptTokens: c.prompt, outputTokens: c.output,
      bandwidthGBs: typeof bw === "number" ? bw : undefined, relErr: d.relErr.value,
    },
    curveMax: Math.max(2, c.users),
  };
}

export const fmtCount = (r: Range): string => rangeText(`${r.low}`, `${r.typical}`, `${r.high}`);
export const fmtTps = (r: Range): string => rangeText(r.low.toFixed(1), r.typical.toFixed(1), r.high.toFixed(1)) + " tok/s";

export const NOT_MODELLED_TEXT: Record<NotModelled, string> = {
  activation_peak: "đỉnh activation khi chạy profile",
  non_torch_memory: "bộ nhớ ngoài torch (CUDA context, NCCL)",
  cuda_graph_memory: "bộ nhớ CUDA graph",
  prefix_cache_sharing: "chia sẻ block nhờ prefix cache",
  preemption_dynamics: "preemption và chunked prefill theo thời gian",
  speculative_decoding: "speculative decoding",
  tensor_parallel: "tensor parallel (nhiều GPU)",
  moe_experts_touched_grow_with_batch: "MoE: batch lớn chạm nhiều expert hơn, nên tok/s ở đây lạc quan",
};

export function isUnverified(d: UiData, c: ServeConfig): boolean {
  const m = d.models.find((x) => x.id === c.model)!;
  const h = d.hardware.find((x) => x.id === c.hw)!;
  const rt = c.util == null ? [d.vllm?.status, d.vllm?.settings.gpu_memory_utilization_default?.status] : [];
  return [m.status, ...Object.values(m.fields).map((f) => f.status), h.status, h.fields.memory_gb.status,
    h.fields.memory_bandwidth_gbs?.status, ...rt].includes("provisional");
}

export function summary(d: UiData, c: ServeConfig, s: ServeResult): string {
  const r = s.r;
  const unv = isUnverified(d, c) ? ` — dùng dữ liệu ${UNVERIFIED}` : "";
  if (r.kvPool.typical <= 0) return `Không chạy được: trọng số chiếm hết bộ nhớ vLLM${unv}`;
  const head = r.poolFull
    ? `Phục vụ ${fmtCount(r.usersServed)} người, ${fmtCount(r.usersQueued)} phải chờ`
    : r.usersQueued.high > 0
    ? `Phục vụ ${fmtCount(r.usersServed)} người, có thể ${fmtCount(r.usersQueued)} phải chờ`
    : `Đủ chỗ cho cả ${c.users} người`;
  return `${head}${unv}`;
}

const srcs = (d: UiData, ...files: string[]): Source[] =>
  (d.vllm?.code_sources ?? []).filter((x) => files.some((f) => x.url.includes(f)));
const codeInput = (d: UiData, what: string, ...files: string[]): Input =>
  ({ name: "vLLM (mã nguồn engine đã đối chiếu)", value: what, sources: srcs(d, ...files),
    note: "Nguồn lấy từ các ca golden data/golden/formula-vllm-*.json." });

export type PartKey = "weights" | "requested" | "reserve" | "pool" | "blocks" | "null" | "free" | "served" | "queued" | "tps" | "aggregate";

export function serveDetails(d: UiData, c: ServeConfig, s: ServeResult, unit: Unit): Record<PartKey, Detail> {
  const r = s.r;
  const m = d.models.find((x) => x.id === c.model)!;
  const h = d.hardware.find((x) => x.id === c.hw)!;
  const w = WEIGHT_DTYPES.find((x) => x.id === c.wdtype)!;
  const err = relErrInput(d);
  const f = (...names: string[]) => names.map((n) => field(m, n)).filter((x): x is Input => !!x);
  const def = d.vllm?.settings.gpu_memory_utilization_default;
  const util: Input[] = [
    ...(c.util != null ? [{ name: "gpu_memory_utilization", value: String(c.util), note: "người dùng nhập" }] : []),
    ...(def ? [{ name: `gpu_memory_utilization mặc định (vLLM ${d.vllm!.version})`, value: String(def.value), status: def.status, sources: def.sources, note: def.note }] : []),
  ];
  const memory = [field(h, "memory_gb")].filter((x): x is Input => !!x);
  const block: Input = { name: "block_size", value: String(r.blockSize),
    note: r.blockSize !== c.block ? `vLLM tự nâng từ ${c.block} để một block attention chứa vừa trạng thái Gated DeltaNet (căn theo trang mamba)`
      : r.blockSize === VLLM_DEFAULT_BLOCK_SIZE ? "mặc định của vLLM (--block-size không đặt)" : `người dùng nhập; mặc định ${VLLM_DEFAULT_BLOCK_SIZE}` };
  const blockSrc = codeInput(d, `block_size mặc định ${VLLM_DEFAULT_BLOCK_SIZE}; block_size từ attention backend`, "config/cache.py", "attention/backend.py");
  const kvDtype: Input = { name: "kv_dtype (--kv-cache-dtype)", value: c.kv, note: "byte/phần tử theo engine KV_BYTES" };
  const perTok = m.attention === "mla" ? "(kv_lora_rank + qk_rope_head_dim)" : m.attention === "mha" ? "2 × num_attention_heads × head_dim" : "2 × num_key_value_heads × head_dim";
  const kvFields = m.attention === "mla" ? f("num_hidden_layers", "kv_lora_rank", "qk_rope_head_dim")
    : f("num_hidden_layers", m.attention === "mha" ? "num_attention_heads" : "num_key_value_heads", "head_dim");
  const reqText = fmtSpan({ low: r.requestedBytes, typical: r.requestedBytes, high: r.requestedBytes }, unit);
  const total = (h.fields.memory_gb.value as number) * 1e9;
  const tokens: Input[] = [{ name: "prompt_tokens (trung bình)", value: String(c.prompt) }, { name: "output_tokens (trung bình)", value: String(c.output) }];
  const notModelled = `Chưa mô hình hoá: ${r.notModelled.map((k) => NOT_MODELLED_TEXT[k]).join("; ")}.`;
  const servedFormula = `served = min(users, floor(total_blocks / blocks_per_user)); ${perUserFormula(r)}`;
  const tpsInputs: Input[] = [
    ...[field(h, "memory_bandwidth_gbs")].filter((x): x is Input => !!x),
    ...f("params_active", "params_total", "params_mtp", "num_experts"), ...kvFields, kvDtype, ...tokens, err,
  ];
  const tpsNote = (s.tpsError ? `${errorText(s.tpsError)}. ` : "")
    + "Trần băng thông: mỗi bước decode đọc trọng số active một lần và KV của mọi người đang chạy (ở cuối request). Chưa nhân hệ số hiệu suất; prefill và người đang chờ không tính.";
  return {
    weights: {
      title: `Trọng số: ${fmtSpan(r.weights, unit)}`,
      formula: `weights = (params_total − params_mtp) × bpw / 8; bpw = ${w.bpw} (${w.id}). vLLM chỉ nạp đầu MTP khi bật speculative decoding.`,
      inputs: [...f("params_total", "params_mtp", "torch_dtype"), { name: "bpw", value: String(w.bpw), note: w.label }, err],
      note: WEIGHT_NOTE,
    },
    requested: {
      title: `Bộ nhớ vLLM xin: ${reqText}`,
      formula: "requested = ceil(memory_gb × 1e9 × gpu_memory_utilization)",
      inputs: [...memory, ...util, codeInput(d, "request_memory", "worker/utils.py")],
    },
    reserve: {
      title: `Phần vLLM không dùng: ${fmtSpan({ low: total - r.requestedBytes, typical: total - r.requestedBytes, high: total - r.requestedBytes }, unit)}`,
      formula: "reserve = memory_gb × 1e9 − requested (1 − gpu_memory_utilization)",
      inputs: [...memory, ...util],
      note: "Để lại cho tiến trình khác trên GPU; không thuộc pool KV.",
    },
    pool: {
      title: `Pool KV: ${r.kvPool.typical <= 0 ? "không còn chỗ" : fmtSpan(r.kvPool, unit)}`,
      formula: "kv_pool = requested − weights (vLLM còn trừ activation, bộ nhớ ngoài torch, CUDA graph: chưa có trong engine)",
      inputs: [{ name: "requested", value: reqText }, { name: "weights", value: fmtSpan(r.weights, unit) }, err, codeInput(d, "available_kv_cache_memory_bytes", "gpu_worker.py")],
      note: `${notModelled} Pool thực tế nhỏ hơn.`,
    },
    blocks: {
      title: `Pool chia thành ${fmtCount(r.totalBlocks)} block, mỗi block ${fmtSpan(r.bytesPerBlock, unit)}`,
      formula: `bytes_per_block = Σ_layer block_size × ${perTok} × bytes(kv_dtype); total_blocks = floor(kv_pool / bytes_per_block) − 1 (null block)`,
      inputs: [...kvFields, kvDtype, block, blockSrc, err, codeInput(d, "1 KV cache group cho model toàn full attention; page size; null block", "kv_cache_planning.py", "kv_cache_interface.py", "block_pool.py")],
      note: "Model chỉ có layer full attention: vLLM xếp mọi layer vào một KV cache group, nên một block giữ KV của block_size token ở mọi layer. Mỗi ô trên lưới là một block.",
    },
    null: {
      title: "Null block",
      formula: "block đầu tiên của pool được giữ làm null block, không cấp cho request nào",
      inputs: [codeInput(d, "null_block = free_block_queue.popleft()", "block_pool.py")],
    },
    free: {
      title: `Block còn trống: ${Math.max(0, r.totalBlocks.typical - r.allocation.length * r.blocksPerUser)} (điển hình)`,
      formula: "free = total_blocks − served × blocks_per_user",
      inputs: [{ name: "total_blocks", value: fmtCount(r.totalBlocks) }, { name: "blocks_per_user", value: String(r.blocksPerUser) }, { name: "served", value: fmtCount(r.usersServed) }],
      note: r.poolFull ? "Số block trống ít hơn blocks_per_user: không đủ cho thêm một người." : undefined,
    },
    served: {
      title: `Phục vụ cùng lúc: ${fmtCount(r.usersServed)} người`,
      formula: servedFormula,
      inputs: [{ name: "users", value: String(c.users) }, ...tokens, block, { name: "total_blocks", value: fmtCount(r.totalBlocks) }, codeInput(d, "num_required_blocks = cdiv(num_tokens, block_size)", "single_type_kv_cache_manager.py")],
      note: "Mỗi người giữ đủ block cho prompt + output ở cuối request. Người đến sau chờ đến khi có người xong và trả block.",
    },
    queued: {
      title: `Phải chờ: ${fmtCount(r.usersQueued)} người`,
      formula: "queued = users − served",
      inputs: [{ name: "users", value: String(c.users) }, { name: "served", value: fmtCount(r.usersServed) }],
      note: notModelled,
    },
    tps: {
      title: r.perUserTps ? `tok/s mỗi người khi ${fmtCount(r.usersServed)} người chạy: ${fmtTps(r.perUserTps)}` : "tok/s mỗi người: chưa có",
      formula: "tok/s mỗi người = bandwidth / (weights_active + max(1, served) × kv_read_per_user); kv_read_per_user = KV của (prompt + output) token",
      inputs: tpsInputs,
      note: `${tpsNote} Với 1 người: ${s.one.perUserTps ? fmtTps(s.one.perUserTps) : "chưa có"}.`,
    },
    aggregate: {
      title: `tok/s tổng: ${r.aggregateTps ? fmtTps(r.aggregateTps) : "chưa có"}`,
      formula: "tok/s tổng = served × tok/s mỗi người",
      inputs: tpsInputs,
      note: tpsNote,
    },
  };
}

export function userDetail(c: ServeConfig, s: ServeResult, user: number): Detail {
  const a = s.r.allocation[user];
  return {
    title: `Người ${user + 1}: block ${a.firstBlock + 1}–${a.firstBlock + a.blocks} (${a.blocks} block)`,
    formula: perUserFormula(s.r),
    inputs: [{ name: "prompt_tokens (trung bình)", value: String(c.prompt) }, { name: "output_tokens (trung bình)", value: String(c.output) }, { name: "block_size", value: String(s.r.blockSize) }],
    note: "Vẽ liền nhau cho dễ nhìn; vLLM cấp block từ hàng đợi block trống nên trên GPU chúng không nhất thiết liền nhau. Block cuối có thể chưa đầy token.",
  };
}
