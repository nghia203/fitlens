// View 6 "Phục vụ được bao nhiêu người?": pure view-model. Every number comes from engine/src/concurrency.ts
// (vLLM paged KV pool); buildServe and vllmSupport run in the worker, the rest only formats.
import { simulateConcurrency, VLLM_DEFAULT_BLOCK_SIZE, type ConcurrencyInput, type ConcurrencyResult, type NotModelled } from "../../engine/src/concurrency.ts";
import { EngineError, type KvDtype, type Range } from "../../engine/src/memory.ts";
import { field, rangeText, relErrInput, shapeOf, UNVERIFIED, type Detail, type Input, type Source, type UiData, type Unit } from "./fitbar.ts";
import { fmtSpan } from "./layers.ts";
import { t } from "./i18n.ts";

export const TITLE = () => t("Phục vụ được bao nhiêu người?", "How many users can it serve?");
// engine/src/concurrency.ts VLLM_KV_DTYPES (the engine refuses the others for vLLM).
export const VLLM_KV: KvDtype[] = ["bf16", "f16", "fp8"];
// vLLM loads the checkpoint dtype. Only 16-bit is offered: GGUF bpw from data/quant are llama.cpp formats, not vLLM's.
// Checkpoint storage precision. bpw adds the per-group scales: FP8 block scales are negligible; INT4 AWQ/GPTQ group 128 adds an FP16 scale
// and packed zero per group (~0.25); NVFP4 adds one FP8 scale per 16 values (0.5).
export const WEIGHT_DTYPES = () => [
  { id: "bf16", label: t("BF16 / FP16 (16 bpw, 2 byte mỗi tham số)", "BF16 / FP16 (16 bpw, 2 bytes per parameter)"), bpw: 16 },
  { id: "fp8", label: t("FP8 (8 bpw, scale theo block)", "FP8 (8 bpw, per-block scales)"), bpw: 8 },
  { id: "int4", label: t("INT4 AWQ / GPTQ, group 128 (~4.25 bpw gồm scale và zero)", "INT4 AWQ / GPTQ, group 128 (~4.25 bpw with scale and zero)"), bpw: 4.25 },
  { id: "nvfp4", label: t("NVFP4 (4.5 bpw gồm scale FP8 mỗi 16 giá trị)", "NVFP4 (4.5 bpw with an FP8 scale per 16 values)"), bpw: 4.5 },
];
export const WEIGHT_NOTE = () => t("vLLM nạp đúng dtype của checkpoint: chọn mức khớp với checkpoint bạn chạy (model có đuôi FP8/AWQ/NVFP4 thường đã lượng tử hoá sẵn). bpw áp cho mọi tham số, trong khi checkpoint lượng tử hoá thường giữ embedding và lm_head ở 16 bit, nên với FP8/INT4/NVFP4 trọng số thực tế có thể lớn hơn số này một chút. Không dùng bpw của GGUF (llama.cpp) cho vLLM.", "vLLM loads the checkpoint's own dtype: pick the one that matches the checkpoint you run (models ending in FP8/AWQ/NVFP4 are usually quantized already). bpw applies to every parameter, while quantized checkpoints usually keep the embedding and lm_head at 16 bits, so with FP8/INT4/NVFP4 the real weights can be a little larger than this. Do not use GGUF (llama.cpp) bpw for vLLM.");

export interface ServeConfig {
  model: string; hw: string; wdtype: string; kv: KvDtype;
  util: number | null; // null = data/runtimes/vllm.json default
  block: number; users: number; prompt: number; output: number;
  tp?: number; // --tensor-parallel-size over identical GPUs, default 1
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

const tiny = (m: UiData["models"][number], tp = 1) => simulateConcurrency({ model: shapeOf(m), weightBpw: 16, kvDtype: "bf16", memoryGb: 1,
  gpuMemoryUtilization: 1, users: 1, promptTokens: 1, outputTokens: 0, relErr: 0, tensorParallel: tp });

// GPU counts up to max that vLLM can split this model over: its attention, KV and Gated DeltaNet heads must divide evenly.
export function tpChoices(d: UiData, model: string, max: number): number[] {
  const m = d.models.find((x) => x.id === model);
  return !m ? [] : Array.from({ length: max }, (_, k) => k + 1).filter((tp) => {
    try { tiny(m, tp); return true; } catch (e) { if (!(e instanceof EngineError)) throw e; return !/tensor_parallel_size/.test(e.message); }
  });
}

// Which shown models the vLLM pool model covers; runs every model once with a tiny config.
export function vllmSupport(d: UiData): { id: string; error: string | null }[] {
  return d.models.map((m) => {
    try {
      tiny(m);
      return { id: m.id, error: null };
    } catch (e) {
      if (!(e instanceof EngineError)) throw e;
      return { id: m.id, error: errorText(e.message) };
    }
  });
}

const HYBRID = () => t("vLLM cấp phát hybrid chưa được mô hình hoá cho model này", "vLLM's hybrid allocation is not modelled yet for this model");
const KIND_VI = { full: "full", sliding: "sliding", linear: "Gated DeltaNet" } as const;
// Hybrid models hold blocks in several KV cache groups (vLLM hybrid allocator); one group = the old formula.
export function perUserFormula(r: ConcurrencyResult): string {
  if (r.groups.length <= 1) return `blocks_per_user = ceil((prompt + output) / block_size) = ceil(${r.tokensPerUser} / ${r.blockSize}) = ${r.blocksPerUser}`;
  const parts = r.groups.map((g, k) => `${t("nhóm", "group")} ${k + 1} ${KIND_VI[g.kind]} (${g.layers} layer${t("", g.layers === 1 ? "" : "s")}): ${g.blocksPerUser}`);
  return `blocks_per_user = ${t(`tổng qua ${r.groups.length} nhóm KV của vLLM`, `sum over vLLM's ${r.groups.length} KV groups`)} = ${parts.join(" + ")} = ${r.blocksPerUser}`
    + t(" (full: ceil(T / block_size); sliding: chỉ block trong cửa sổ; Gated DeltaNet: 1–2 block trạng thái)", " (full: ceil(T / block_size); sliding: only the blocks in the window; Gated DeltaNet: 1–2 state blocks)");
}

export function errorText(msg: string): string {
  const map: [RegExp, string][] = [
    [/sliding-window|linear-attention/, `${HYBRID()} ${t("(có layer sliding-window hoặc linear attention)", "(has sliding-window or linear attention layers)")}`],
    [/Mamba2 hybrid/, `${HYBRID()} ${t("(có layer Mamba2)", "(has Mamba2 layers)")}`],
    [/DSA indexer/, `${HYBRID()} ${t("(có cache của DSA indexer)", "(has a DSA indexer cache)")}`],
    [/KV-shared/, `${HYBRID()} ${t("(có layer dùng chung KV)", "(has KV-shared layers)")}`],
    [/Gated DeltaNet state needs torch_dtype/, t("Hồ sơ model thiếu torch_dtype (hoặc mamba_ssm_dtype): chưa tính được kích thước trạng thái Gated DeltaNet trong vLLM", "The model profile lacks torch_dtype (or mamba_ssm_dtype): the Gated DeltaNet state size in vLLM cannot be computed yet")],
    [/different KV sizes/, `${HYBRID()} ${t("(layer full và sliding có kích thước KV khác nhau)", "(full and sliding layers have different KV sizes)")}`],
    [/linear_\* sizes without/, t("Hồ sơ model có kích thước linear_* nhưng thiếu layer_types: không biết layer nào là full attention", "The model profile has linear_* sizes but no layer_types: which layers are full attention is unknown")],
    [/fp8 MLA/, t("Cache MLA fp8 của vLLM (fp8_ds_mla) chưa được mô hình hoá", "vLLM's fp8 MLA cache (fp8_ds_mla) is not modelled yet")],
    [/tensor_parallel_size \d+ does not divide/, t("vLLM chia đều các head của model (attention, KV, Gated DeltaNet) cho từng GPU: số GPU đang chọn không chia được với model này", "vLLM splits the model's heads (attention, KV, Gated DeltaNet) evenly over the GPUs: the selected GPU count does not divide them for this model")],
    [/KV cache dtype must be/, t(`KV dtype này không dùng được với vLLM trong engine (chỉ ${VLLM_KV.join(", ")})`, `This KV dtype is not available for vLLM in the engine (only ${VLLM_KV.join(", ")})`)],
    [/params_total is required/, t("Hồ sơ model thiếu params_total", "The model profile lacks params_total")],
    [/params_active/, t("Model MoE thiếu params_active: chưa tính được tok/s", "The MoE model lacks params_active: tok/s cannot be computed yet")],
    [/bandwidth must be positive/, t("Phần cứng chưa có băng thông bộ nhớ", "The hardware has no memory bandwidth yet")],
    [/gpu_memory_utilization/, t("gpu_memory_utilization phải nằm trong (0, 1]", "gpu_memory_utilization must be in (0, 1]")],
    [/block_size/, t("block_size phải là số nguyên dương", "block_size must be a positive integer")],
    [/prompt_tokens \+ output_tokens/, t("Prompt + output phải có ít nhất 1 token", "Prompt + output must be at least 1 token")],
  ];
  return map.find(([re]) => re.test(msg))?.[1] ?? t(`Không tính được: ${msg}`, `Cannot compute: ${msg}`);
}

export function defaultUtil(d: UiData): number | null {
  const v = d.vllm?.settings.gpu_memory_utilization_default?.value;
  return typeof v === "number" ? v : null;
}

export function serveInput(d: UiData, c: ServeConfig): ServeInput {
  const m = d.models.find((x) => x.id === c.model);
  const h = d.hardware.find((x) => x.id === c.hw);
  const w = WEIGHT_DTYPES().find((x) => x.id === c.wdtype);
  const util = c.util ?? defaultUtil(d);
  if (!m || !h || !w) throw new Error(t("cấu hình không có trong dữ liệu", "this setup is not in the data"));
  if (util == null) throw new Error(t("chưa có gpu_memory_utilization mặc định của vLLM trong dữ liệu (data/runtimes/vllm.json)", "vLLM's default gpu_memory_utilization is not in the data yet (data/runtimes/vllm.json)"));
  const bw = h.fields.memory_bandwidth_gbs?.value;
  return {
    main: {
      model: shapeOf(m), weightBpw: w.bpw, kvDtype: c.kv, memoryGb: h.fields.memory_gb.value as number,
      gpuMemoryUtilization: util, blockSize: c.block, users: c.users, promptTokens: c.prompt, outputTokens: c.output,
      bandwidthGBs: typeof bw === "number" ? bw : undefined, relErr: d.relErr.value, tensorParallel: c.tp ?? 1,
    },
    curveMax: Math.max(2, c.users),
  };
}

export const fmtCount = (r: Range): string => rangeText(`${r.low}`, `${r.typical}`, `${r.high}`);
export const fmtTps = (r: Range): string => rangeText(r.low.toFixed(1), r.typical.toFixed(1), r.high.toFixed(1)) + " tok/s";

export const NOT_MODELLED_TEXT = (): Record<NotModelled, string> => ({
  activation_peak: t("đỉnh activation khi chạy profile", "the activation peak while profiling"),
  non_torch_memory: t("bộ nhớ ngoài torch (CUDA context, NCCL)", "memory outside torch (CUDA context, NCCL)"),
  cuda_graph_memory: t("bộ nhớ CUDA graph", "CUDA graph memory"),
  prefix_cache_sharing: t("chia sẻ block nhờ prefix cache", "blocks shared through the prefix cache"),
  preemption_dynamics: t("preemption và chunked prefill theo thời gian", "preemption and chunked prefill over time"),
  speculative_decoding: "speculative decoding",
  tp_replicated_weights: t("phần trọng số mọi GPU đều giữ nguyên (norm, router MoE, KV head nhân bản khi ít head hơn GPU)", "the weights every GPU keeps whole (norms, MoE routers, KV heads copied when there are fewer heads than GPUs)"),
  tp_communication: t("thời gian all-reduce giữa các GPU sau mỗi layer, nên tok/s ở đây lạc quan", "the all-reduce time between GPUs after every layer, so tok/s here is optimistic"),
  moe_experts_touched_grow_with_batch: t("MoE: batch lớn chạm nhiều expert hơn, nên tok/s ở đây lạc quan", "MoE: large batches touch more experts, so tok/s here is optimistic"),
});

export function isUnverified(d: UiData, c: ServeConfig): boolean {
  const m = d.models.find((x) => x.id === c.model)!;
  const h = d.hardware.find((x) => x.id === c.hw)!;
  const rt = c.util == null ? [d.vllm?.status, d.vllm?.settings.gpu_memory_utilization_default?.status] : [];
  return [m.status, ...Object.values(m.fields).map((f) => f.status), h.status, h.fields.memory_gb.status,
    h.fields.memory_bandwidth_gbs?.status, ...rt].includes("provisional");
}

export function summary(d: UiData, c: ServeConfig, s: ServeResult): string {
  const r = s.r;
  const unv = isUnverified(d, c) ? t(` — dùng dữ liệu ${UNVERIFIED()}`, ` — uses ${UNVERIFIED()} data`) : "";
  if (r.kvPool.typical <= 0) return `${t("Không chạy được: trọng số chiếm hết bộ nhớ vLLM", "Cannot run: the weights take all of vLLM's memory")}${unv}`;
  const head = r.poolFull
    ? t(`Phục vụ ${fmtCount(r.usersServed)} người, ${fmtCount(r.usersQueued)} phải chờ`, `Serves ${fmtCount(r.usersServed)} users, ${fmtCount(r.usersQueued)} must wait`)
    : r.usersQueued.high > 0
    ? t(`Phục vụ ${fmtCount(r.usersServed)} người, có thể ${fmtCount(r.usersQueued)} phải chờ`, `Serves ${fmtCount(r.usersServed)} users, ${fmtCount(r.usersQueued)} may have to wait`)
    : t(`Đủ chỗ cho cả ${c.users} người`, `Room for all ${c.users} users`);
  return `${head}${unv}`;
}

const srcs = (d: UiData, ...files: string[]): Source[] =>
  (d.vllm?.code_sources ?? []).filter((x) => files.some((f) => x.url.includes(f)));
const codeInput = (d: UiData, what: string, ...files: string[]): Input =>
  ({ name: t("vLLM (mã nguồn engine đã đối chiếu)", "vLLM (engine source checked against)"), value: what, sources: srcs(d, ...files),
    note: t("Nguồn lấy từ các ca golden data/golden/formula-vllm-*.json.", "Sources from the golden cases data/golden/formula-vllm-*.json.") });

export type PartKey = "weights" | "requested" | "reserve" | "pool" | "blocks" | "null" | "free" | "served" | "queued" | "tps" | "aggregate";

export function serveDetails(d: UiData, c: ServeConfig, s: ServeResult, unit: Unit): Record<PartKey, Detail> {
  const r = s.r;
  const m = d.models.find((x) => x.id === c.model)!;
  const h = d.hardware.find((x) => x.id === c.hw)!;
  const w = WEIGHT_DTYPES().find((x) => x.id === c.wdtype)!;
  const err = relErrInput(d);
  const f = (...names: string[]) => names.map((n) => field(m, n)).filter((x): x is Input => !!x);
  const def = d.vllm?.settings.gpu_memory_utilization_default;
  const util: Input[] = [
    ...(c.util != null ? [{ name: "gpu_memory_utilization", value: String(c.util), note: t("người dùng nhập", "entered by you") }] : []),
    ...(def ? [{ name: t(`gpu_memory_utilization mặc định (vLLM ${d.vllm!.version})`, `default gpu_memory_utilization (vLLM ${d.vllm!.version})`), value: String(def.value), status: def.status, sources: def.sources, note: def.note }] : []),
  ];
  const memory = [field(h, "memory_gb")].filter((x): x is Input => !!x);
  const block: Input = { name: "block_size", value: String(r.blockSize),
    note: r.blockSize !== c.block ? t(`vLLM tự nâng từ ${c.block} để một block attention chứa vừa trạng thái Gated DeltaNet (căn theo trang mamba)`, `vLLM raises it from ${c.block} so one attention block holds the Gated DeltaNet state (aligned to the mamba page)`)
      : r.blockSize === VLLM_DEFAULT_BLOCK_SIZE ? t("mặc định của vLLM (--block-size không đặt)", "vLLM's default (--block-size not set)") : t(`người dùng nhập; mặc định ${VLLM_DEFAULT_BLOCK_SIZE}`, `entered by you; default ${VLLM_DEFAULT_BLOCK_SIZE}`) };
  const blockSrc = codeInput(d, t(`block_size mặc định ${VLLM_DEFAULT_BLOCK_SIZE}; block_size từ attention backend`, `default block_size ${VLLM_DEFAULT_BLOCK_SIZE}; block_size from the attention backend`), "config/cache.py", "attention/backend.py");
  const kvDtype: Input = { name: "kv_dtype (--kv-cache-dtype)", value: c.kv, note: t("byte/phần tử theo engine KV_BYTES", "bytes per element from the engine's KV_BYTES") };
  // Tensor parallel: memory is one GPU's (each has its own pool); blocks, users and tok/s are the server's.
  const tp = c.tp ?? 1, per = tp > 1 ? t(" mỗi GPU", " per GPU") : "";
  const perTok = m.attention === "mla" ? "(kv_lora_rank + qk_rope_head_dim)"
    : m.attention === "mha" ? `2 × ${tp > 1 ? "(num_attention_heads / tp)" : "num_attention_heads"} × head_dim`
    : `2 × ${tp > 1 ? "max(1, num_key_value_heads // tp)" : "num_key_value_heads"} × head_dim`;
  const tpIn: Input[] = tp > 1 ? [{ name: "tensor_parallel_size", value: String(tp), note: t("số GPU giống nhau, mỗi GPU một worker với pool riêng", "identical GPUs, one worker with its own pool on each") },
    codeInput(d, t("KV head mỗi GPU; số block lấy theo GPU ít block nhất", "KV heads per GPU; the block count of the GPU with the fewest"), "config/model.py", "kv_cache_planning.py")] : [];
  const kvFields = m.attention === "mla" ? f("num_hidden_layers", "kv_lora_rank", "qk_rope_head_dim")
    : f("num_hidden_layers", m.attention === "mha" ? "num_attention_heads" : "num_key_value_heads", "head_dim");
  const reqText = fmtSpan({ low: r.requestedBytes, typical: r.requestedBytes, high: r.requestedBytes }, unit);
  // vLLM reads the card's real total: the vendor's GB are GiB (engine simulateConcurrency).
  const total = (h.fields.memory_gb.value as number) * 2 ** 30;
  const tokens: Input[] = [{ name: t("prompt_tokens (trung bình)", "prompt_tokens (average)"), value: String(c.prompt) }, { name: t("output_tokens (trung bình)", "output_tokens (average)"), value: String(c.output) }];
  const notModelled = `${t("Chưa mô hình hoá", "Not modelled yet")}: ${r.notModelled.map((k) => NOT_MODELLED_TEXT()[k]).join("; ")}.`;
  const servedFormula = `served = min(users, floor(total_blocks / blocks_per_user)); ${perUserFormula(r)}`;
  const tpsInputs: Input[] = [
    ...[field(h, "memory_bandwidth_gbs")].filter((x): x is Input => !!x),
    ...f("params_active", "params_total", "params_mtp", "num_experts"), ...kvFields, ...tpIn, kvDtype, ...tokens, err,
  ];
  const tpsNote = (s.tpsError ? `${errorText(s.tpsError)}. ` : "")
    + (tp > 1 ? t(`Trên ${tp} GPU, mỗi GPU đọc phần trọng số và KV của nó cùng lúc với các GPU khác; thời gian all-reduce giữa các GPU chưa tính nên số này lạc quan hơn. `, `On ${tp} GPUs, each GPU reads its own share of the weights and KV at the same time as the others; the all-reduce time between GPUs is not counted, so this is more optimistic. `) : "")
    + t("Trần băng thông: mỗi bước decode đọc trọng số active một lần và KV của mọi người đang chạy (ở cuối request). Chưa nhân hệ số hiệu suất; prefill và người đang chờ không tính.", "Bandwidth ceiling: each decode step reads the active weights once and the KV of every running user (at the end of the request). No efficiency factor yet; prefill and waiting users are not counted.");
  return {
    weights: {
      title: `${t("Trọng số", "Weights")}${per}: ${fmtSpan(r.weights, unit)}`,
      formula: `weights = (params_total − params_mtp) × bpw / 8${tp > 1 ? " / tp" : ""}; bpw = ${w.bpw} (${w.id}). ${t("vLLM chỉ nạp đầu MTP khi bật speculative decoding.", "vLLM loads the MTP head only with speculative decoding on.")}`,
      inputs: [...f("params_total", "params_mtp", "torch_dtype"), { name: "bpw", value: String(w.bpw), note: w.label }, ...tpIn, err],
      note: tp > 1 ? `${WEIGHT_NOTE()} ${t("Tensor parallel chia mọi lớp linear, embedding và expert cho các GPU; norm, router MoE và KV head nhân bản thì GPU nào cũng giữ nguyên, nên trọng số mỗi GPU thực tế lớn hơn số này một chút.", "Tensor parallel splits every linear layer, the embedding and the experts over the GPUs; norms, MoE routers and copied KV heads stay whole on every GPU, so the real weights per GPU are a little larger than this.")}` : WEIGHT_NOTE(),
    },
    requested: {
      title: `${t("Bộ nhớ vLLM xin", "Memory vLLM requests")}${per}: ${reqText}`,
      formula: "requested = ceil(memory_gb × 2^30 × gpu_memory_utilization)",
      inputs: [...memory, ...util, codeInput(d, "request_memory", "worker/utils.py")],
      note: t("vLLM lấy tổng bộ nhớ thật mà torch đọc được. \"GB\" bộ nhớ GPU của hãng thực ra là GiB (H100 80 GB: nvidia-smi báo 81559 MiB), nên tính memory_gb × 2^30, nhỉnh hơn số driver báo vài trăm MiB.",
        "vLLM takes the real total memory torch reads. A GPU's \"GB\" from the vendor are in fact GiB (H100 80 GB: nvidia-smi reports 81559 MiB), so this is memory_gb × 2^30, a few hundred MiB above what the driver reports."),
    },
    reserve: {
      title: `${t("Phần vLLM không dùng", "Left unused by vLLM")}: ${fmtSpan({ low: total - r.requestedBytes, typical: total - r.requestedBytes, high: total - r.requestedBytes }, unit)}`,
      formula: "reserve = memory_gb × 2^30 − requested (1 − gpu_memory_utilization)",
      inputs: [...memory, ...util],
      note: t("Để lại cho tiến trình khác trên GPU; không thuộc pool KV.", "Left for other processes on the GPU; not part of the KV pool."),
    },
    pool: {
      title: `${t("Pool KV", "KV pool")}${per}: ${r.kvPool.typical <= 0 ? t("không còn chỗ", "no room left") : fmtSpan(r.kvPool, unit)}`,
      formula: t("kv_pool = requested − weights (vLLM còn trừ activation, bộ nhớ ngoài torch, CUDA graph: chưa có trong engine)", "kv_pool = requested − weights (vLLM also subtracts activations, memory outside torch, CUDA graphs: not in the engine yet)"),
      inputs: [{ name: "requested", value: reqText }, { name: "weights", value: fmtSpan(r.weights, unit) }, err, codeInput(d, "available_kv_cache_memory_bytes", "gpu_worker.py")],
      note: `${notModelled} ${t("Pool thực tế nhỏ hơn.", "The real pool is smaller.")}`,
    },
    blocks: {
      title: t(`Pool chia thành ${fmtCount(r.totalBlocks)} block, mỗi block ${fmtSpan(r.bytesPerBlock, unit)}`, `The pool splits into ${fmtCount(r.totalBlocks)} blocks of ${fmtSpan(r.bytesPerBlock, unit)}`),
      formula: `bytes_per_block = Σ_layer block_size × ${perTok} × bytes(kv_dtype); total_blocks = floor(kv_pool / bytes_per_block) − 1 (null block)`,
      inputs: [...kvFields, ...tpIn, kvDtype, block, blockSrc, err, codeInput(d, t("1 KV cache group cho model toàn full attention; page size; null block", "1 KV cache group for an all-full-attention model; page size; null block"), "kv_cache_planning.py", "kv_cache_interface.py", "block_pool.py")],
      note: t("Model chỉ có layer full attention: vLLM xếp mọi layer vào một KV cache group, nên một block giữ KV của block_size token ở mọi layer. Mỗi ô trên lưới là một block.", "The model has only full attention layers: vLLM puts every layer in one KV cache group, so one block holds the KV of block_size tokens in every layer. Each cell of the grid is one block.")
        + (tp > 1 ? ` ${t(`Mỗi GPU có pool riêng với cùng số block, và một block gồm phần KV của nó trên cả ${tp} GPU, nên đây cũng là số block của cả server.`, `Each GPU has its own pool with the same block count, and one block spans its share of the KV on all ${tp} GPUs, so this is also the whole server's block count.`)}${m.attention === "mla" ? ` ${t("MLA: latent dùng chung cho mọi head nên vLLM không chia nó, GPU nào cũng giữ đủ.", "MLA: the latent is shared by every head, so vLLM does not split it and every GPU keeps all of it.")}` : ""}` : ""),
    },
    null: {
      title: "Null block",
      formula: t("block đầu tiên của pool được giữ làm null block, không cấp cho request nào", "the pool's first block is kept as the null block and given to no request"),
      inputs: [codeInput(d, "null_block = free_block_queue.popleft()", "block_pool.py")],
    },
    free: {
      title: `${t("Block còn trống", "Free blocks")}: ${Math.max(0, r.totalBlocks.typical - r.allocation.length * r.blocksPerUser)} (${t("điển hình", "typical")})`,
      formula: "free = total_blocks − served × blocks_per_user",
      inputs: [{ name: "total_blocks", value: fmtCount(r.totalBlocks) }, { name: "blocks_per_user", value: String(r.blocksPerUser) }, { name: "served", value: fmtCount(r.usersServed) }],
      note: r.poolFull ? t("Số block trống ít hơn blocks_per_user: không đủ cho thêm một người.", "Fewer free blocks than blocks_per_user: not enough for one more user.") : undefined,
    },
    served: {
      title: t(`Phục vụ cùng lúc: ${fmtCount(r.usersServed)} người`, `Served at once: ${fmtCount(r.usersServed)} users`),
      formula: servedFormula,
      inputs: [{ name: "users", value: String(c.users) }, ...tokens, block, { name: "total_blocks", value: fmtCount(r.totalBlocks) }, codeInput(d, "num_required_blocks = cdiv(num_tokens, block_size)", "single_type_kv_cache_manager.py")],
      note: t("Mỗi người giữ đủ block cho prompt + output ở cuối request. Người đến sau chờ đến khi có người xong và trả block.", "Each user holds enough blocks for prompt + output at the end of the request. Later users wait until someone finishes and returns blocks."),
    },
    queued: {
      title: t(`Phải chờ: ${fmtCount(r.usersQueued)} người`, `Waiting: ${fmtCount(r.usersQueued)} users`),
      formula: "queued = users − served",
      inputs: [{ name: "users", value: String(c.users) }, { name: "served", value: fmtCount(r.usersServed) }],
      note: notModelled,
    },
    tps: {
      title: r.perUserTps ? t(`tok/s mỗi người khi ${fmtCount(r.usersServed)} người chạy: ${fmtTps(r.perUserTps)}`, `tok/s per user with ${fmtCount(r.usersServed)} users running: ${fmtTps(r.perUserTps)}`) : t("tok/s mỗi người: chưa có", "tok/s per user: not known"),
      formula: tp > 1
        ? t("tok/s mỗi người = bandwidth / (weights_active / tp + max(1, served) × kv_read_per_user_per_gpu); kv_read_per_user_per_gpu = KV một GPU giữ cho (prompt + output) token", "tok/s per user = bandwidth / (weights_active / tp + max(1, served) × kv_read_per_user_per_gpu); kv_read_per_user_per_gpu = the KV one GPU holds for (prompt + output) tokens")
        : t("tok/s mỗi người = bandwidth / (weights_active + max(1, served) × kv_read_per_user); kv_read_per_user = KV của (prompt + output) token", "tok/s per user = bandwidth / (weights_active + max(1, served) × kv_read_per_user); kv_read_per_user = KV of (prompt + output) tokens"),
      inputs: tpsInputs,
      note: `${tpsNote} ${t("Với 1 người", "With 1 user")}: ${s.one.perUserTps ? fmtTps(s.one.perUserTps) : t("chưa có", "not known")}.`,
    },
    aggregate: {
      title: `${t("tok/s tổng", "Total tok/s")}: ${r.aggregateTps ? fmtTps(r.aggregateTps) : t("chưa có", "not known")}`,
      formula: t("tok/s tổng = served × tok/s mỗi người", "total tok/s = served × tok/s per user"),
      inputs: tpsInputs,
      note: tpsNote,
    },
  };
}

export function userDetail(c: ServeConfig, s: ServeResult, user: number): Detail {
  const a = s.r.allocation[user];
  return {
    title: `${t("Người", "User")} ${user + 1}: block ${a.firstBlock + 1}–${a.firstBlock + a.blocks} (${a.blocks} block${t("", a.blocks === 1 ? "" : "s")})`,
    formula: perUserFormula(s.r),
    inputs: [{ name: t("prompt_tokens (trung bình)", "prompt_tokens (average)"), value: String(c.prompt) }, { name: t("output_tokens (trung bình)", "output_tokens (average)"), value: String(c.output) }, { name: "block_size", value: String(s.r.blockSize) }],
    note: t("Vẽ liền nhau cho dễ nhìn; vLLM cấp block từ hàng đợi block trống nên trên GPU chúng không nhất thiết liền nhau. Block cuối có thể chưa đầy token.", "Drawn side by side for clarity; vLLM hands out blocks from its free-block queue, so on the GPU they are not necessarily contiguous. The last block may not be full."),
  };
}
