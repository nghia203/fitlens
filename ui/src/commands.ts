// The command that runs the setup on screen: llama-server, Ollama, vLLM. Pure strings, no memory arithmetic. Each flag maps one
// field of the config the numbers were computed for, so what runs is what was estimated (sources below).
import type { KvDtype } from "../../engine/src/memory.ts";
import type { Source } from "./fitbar.ts";
import { t } from "./i18n.ts";

const LLAMA = "https://github.com/ggml-org/llama.cpp/blob/1579b02545274244eb159d204218d8dfab37baf0";
export const SOURCES: Record<"llama" | "ollama" | "vllm", Source[]> = {
  llama: [
    { url: `${LLAMA}/tools/server/README.md`, title: "llama-server: -m, -c, -ngl, -np, -ub, -ctk/-ctv, --swa-full, --no-kv-unified", retrieved_at: "2026-12-16" },
    { url: `${LLAMA}/src/llama-context.cpp#L395-L401`, title: "n_ctx_seq = n_ctx (unified KV) or n_ctx / n_seq_max: -c is the context of all slots together", retrieved_at: "2026-12-16" },
    { url: "https://github.com/ggml-org/llama.cpp/blob/b13413/common/arg.cpp#L281-L292", title: "-ctk/-ctv types: f32, f16, bf16, f8_e4m3, q8_0, q4_0, q4_1, iq4_nl, q5_0, q5_1", retrieved_at: "2026-12-18" },
    { url: "https://github.com/ggml-org/llama.cpp/blob/b13413/docs/build.md", title: "GGML_CUDA_FA_QUANTS: CUDA FlashAttention kernels built by default for q4_0, q8_0, f16, bf16 only; other pairs fall back to the f16 kernel", retrieved_at: "2026-12-18" },
  ],
  ollama: [{ url: "https://github.com/ollama/ollama/blob/b0741f3afda6eb4416849462805206a3937a5589/docs/faq.mdx", title: "Ollama FAQ: OLLAMA_CONTEXT_LENGTH, OLLAMA_NUM_PARALLEL, OLLAMA_FLASH_ATTENTION, OLLAMA_KV_CACHE_TYPE", retrieved_at: "2026-12-16" }],
  vllm: [{ url: "https://github.com/vllm-project/vllm/blob/d85892a64f90a9df1c03af975ee7010fee535c6d/vllm/engine/arg_utils.py", title: "vLLM engine args: --max-model-len, --max-num-seqs, --kv-cache-dtype, --gpu-memory-utilization, --block-size", retrieved_at: "2026-12-16" }],
};

export interface RunConfig { file: string; layers: number; kv: KvDtype; ctx: number; seq: number; ub?: number; swa?: boolean; nku?: boolean; ngl?: number; ts?: number[] }
export interface Command { text: string; notes: string[] }

// llama.cpp's cache type names (common/arg.cpp kv_cache_types); the engine's fp8 is f8_e4m3.
const LLAMA_KV: Record<KvDtype, string> = { f32: "f32", f16: "f16", bf16: "bf16", fp8: "f8_e4m3", q8_0: "q8_0", q5_1: "q5_1", q5_0: "q5_0", q4_1: "q4_1", q4_0: "q4_0", iq4_nl: "iq4_nl" };
const sh = (s: string) => (/^[\w./:@=-]+$/.test(s) ? s : `'${s.replace(/'/g, `'\\''`)}'`);

// One process, every layer on the GPU (-ngl = layers + 1 also offloads the output layer, and works on builds without "all"),
// -c = context × sequences because llama-server splits -c between its slots.
export function llamaServer(c: RunConfig): Command {
  const f = [`llama-server -m ${sh(c.file)}`, `-c ${c.ctx * c.seq}`, `-ngl ${c.ngl ?? c.layers + 1}`];
  if (c.ts?.length) f.push(`-ts ${c.ts.join(",")}`);
  if (c.seq > 1) f.push(`-np ${c.seq}`);
  if (c.ub && c.ub !== 512) f.push(`-ub ${c.ub}`);
  if (c.kv !== "f16") f.push(`-ctk ${LLAMA_KV[c.kv]} -ctv ${LLAMA_KV[c.kv]}`);
  if (c.swa) f.push("--swa-full");
  if (c.nku) f.push("--no-kv-unified");
  const notes = [t("Đổi đường dẫn sau -m thành file GGUF của bạn.", "Change the path after -m to your GGUF file.")];
  if (c.kv !== "f16" && c.kv !== "f32" && c.kv !== "bf16") notes.push(t("KV lượng tử hoá cho V cần flash attention (-fa, mặc định auto).", "A quantized V cache needs flash attention (-fa, auto by default)."));
  // docs/build.md GGML_CUDA_FA_QUANTS and ggml-cuda/fattn.cu (b13413): what a default CUDA build runs these types with.
  if (c.kv === "q5_1" || c.kv === "q5_0" || c.kv === "q4_1") notes.push(t(`Bản llama.cpp CUDA build mặc định chỉ có kernel flash attention cho KV f16, bf16, q4_0, q8_0: với ${c.kv} nó đổi K/V sang f16 lúc tính attention, chậm hơn và cần thêm bộ nhớ tạm ngoài ước tính. Build với -DGGML_CUDA_FA_QUANTS=all để có kernel riêng.`, `A default CUDA build of llama.cpp has flash attention kernels only for f16, bf16, q4_0 and q8_0 KV: with ${c.kv} it converts K/V to f16 for attention, which is slower and needs temporary memory beyond the estimate. Build with -DGGML_CUDA_FA_QUANTS=all for a dedicated kernel.`));
  if (c.kv === "iq4_nl") notes.push(t("Flash attention trên CUDA không nhận KV iq4_nl, mà V lượng tử hoá cần flash attention: trên GPU NVIDIA hãy chọn q4_0, cùng kích thước.", "Flash attention on CUDA does not take an iq4_nl KV, and a quantized V cache needs flash attention: on NVIDIA GPUs pick q4_0, which is the same size."));
  return { text: f.join(" "), notes };
}

// Ollama sets the context per request and multiplies it by the parallel requests itself; KV types: f16, q8_0, q4_0, with flash attention.
export function ollama(c: RunConfig & { local: boolean; quant: string }): Command {
  const env = [`OLLAMA_CONTEXT_LENGTH=${c.ctx}`];
  if (c.seq > 1) env.push(`OLLAMA_NUM_PARALLEL=${c.seq}`);
  const notes: string[] = [];
  if (c.kv === "q8_0" || c.kv === "q4_0") env.push("OLLAMA_FLASH_ATTENTION=1", `OLLAMA_KV_CACHE_TYPE=${c.kv}`);
  else if (c.kv !== "f16") notes.push(t(`Ollama không có KV ${c.kv} (chỉ f16, q8_0, q4_0): lệnh dùng f16, nên tốn bộ nhớ khác ước tính.`, `Ollama has no ${c.kv} KV (only f16, q8_0, q4_0): the command uses f16, so memory differs from the estimate.`));
  if ((c.ub && c.ub !== 512) || c.swa || c.nku) notes.push(t("Ollama không cho đặt -ub, --swa-full hay --no-kv-unified: bộ nhớ thật có thể khác ước tính.", "Ollama does not expose -ub, --swa-full or --no-kv-unified: real memory may differ from the estimate."));
  const name = c.file.replace(/(-\d{5}-of-\d{5})?\.gguf$/i, "").toLowerCase().replace(/[^a-z0-9._-]+/g, "-");
  const run = c.local
    ? `printf 'FROM ./${c.file.replace(/'/g, "")}\\n' > Modelfile && ollama create ${name} -f Modelfile && ollama run ${name}`
    : `ollama run hf.co/<repo-GGUF>:${c.quant}`;
  if (!c.local) notes.push(t("Thay <repo-GGUF> bằng repo GGUF của model trên Hugging Face (ví dụ bản do cộng đồng lượng tử hoá).", "Replace <repo-GGUF> with the model's GGUF repo on Hugging Face (for example a community quantization)."));
  return { text: `${env.join(" ")} ollama serve\n${run}`, notes };
}

export interface VllmRunConfig { model: string; ctx: number; users: number; kv: string; util: number | null; block: number; defaultBlock: number; tp?: number }
// vLLM serves the Hugging Face repo itself (its own weight format, not a GGUF quant).
export function vllmServe(c: VllmRunConfig): Command {
  const f = [`vllm serve ${sh(c.model)}`, `--max-model-len ${c.ctx}`, `--max-num-seqs ${c.users}`];
  if (c.kv !== "auto") f.push(`--kv-cache-dtype ${c.kv}`);
  if (c.util != null) f.push(`--gpu-memory-utilization ${c.util}`);
  if (c.block !== c.defaultBlock) f.push(`--block-size ${c.block}`);
  if ((c.tp ?? 1) > 1) f.push(`--tensor-parallel-size ${c.tp}`);
  return { text: f.join(" "), notes: [] };
}
