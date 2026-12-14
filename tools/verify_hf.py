#!/usr/bin/env python3
"""Independent re-check of a Hugging Face model profile in data/models, without an LLM.

  python3 tools/verify_hf.py data/models/qwen--qwen3.5-9b.json [more files...]

Re-reads config.json and every safetensors header at the pinned revision, recomputes each
field with code that does NOT import tools/hf_fetch.py (the curator), and writes
reports/verification/models--<slug>.json in the format promote.py and diff_guard.py read.
Web-page sources (hardware, runtimes) still go to the data-verifier agent.
"""
from __future__ import annotations

import json
import math
import os
import re
import struct
import sys
import urllib.request
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import ROOT, load_json, sourced_fields  # noqa: E402

HUB = "https://huggingface.co"


# ---------------------------------------------------------------- pure logic (unit-tested)

def language_config(cfg: dict) -> dict:
    """Multimodal configs keep the language model in a nested block."""
    for key in ("text_config", "llm_config", "language_config"):
        if isinstance(cfg.get(key), dict):
            return cfg[key]
    return cfg


def quant_format(cfg: dict) -> tuple[str | None, int | None]:
    """(quant_method, bits) from quantization_config, top level or in the language block."""
    q = cfg.get("quantization_config") or language_config(cfg).get("quantization_config") or {}
    if q.get("quant_method") == "fp8" and (q.get("expert_dtype") or cfg.get("expert_dtype") or language_config(cfg).get("expert_dtype")) == "fp4":
        return "fp8+fp4", 4  # DeepSeek-V4: FP8 dense layers, FP4 routed experts
    if q.get("quant_method") == "compressed-tensors" and q.get("format") in ("nvfp4-pack-quantized", "mxfp4-pack-quantized"):
        return "fp4-pack-quantized", 4
    if q.get("quant_method") == "compressed-tensors" and q.get("format") == "pack-quantized":
        bits = {(g.get("weights") or {}).get("num_bits") for g in (q.get("config_groups") or {}).values()}
        return "pack-quantized", (bits.pop() if len(bits) == 1 else None)
    return q.get("quant_method"), q.get("bits")


def tensor_param_count(name: str, dtype: str, shape: list[int], quant: tuple[str | None, int | None] = (None, None)) -> int | None:
    """Parameters in one tensor; None when the storage format is unknown to this checker."""
    n = math.prod(shape) if shape else 1
    method, bits = quant
    leaf = name.split(".")[-1]
    if method in ("modelopt", "modelopt_mixed"):  # NVIDIA ModelOpt NVFP4/FP8 (mixed: both in one repo): U8 weight = 2 x FP4 per byte; scales are not parameters
        if leaf in ("weight_scale", "weight_scale_2", "input_scale"):
            return 0
        if dtype == "U8" and leaf == "weight":
            return 2 * n
    if method == "fp8+fp4":  # I8 (or ModelOpt U8) weight = 2 x FP4 per byte; *.scale and ModelOpt scales are not params
        if leaf in ("scale", "weight_scale", "weight_scale_2", "input_scale"):
            return 0
        if dtype in ("I8", "U8") and leaf == "weight":
            return 2 * n
    if method == "awq" and bits in (2, 4, 8):  # AutoAWQ: int32 qweight packs 32/bits values; zeros/scales are not
        if leaf in ("qzeros", "scales"):
            return 0
        if dtype == "I32" and leaf == "qweight":
            return n * 32 // bits
    if method == "gptq" and bits in (2, 4, 8):  # GPTQ: int32 qweight [in*bits/32, out]; zeros/scales/g_idx are not
        if leaf in ("qzeros", "scales", "g_idx"):
            return 0
        if dtype == "I32" and leaf == "qweight":
            return n * 32 // bits
    if method == "fp4-pack-quantized":  # compressed-tensors NVFP4/MXFP4: uint8 weight_packed = 2 x FP4 per byte
        if leaf in ("weight_scale", "weight_global_scale", "input_global_scale"):
            return 0
        if dtype == "U8" and leaf == "weight_packed":
            return 2 * n
    if method == "pack-quantized" and bits in (2, 4, 8):  # compressed-tensors: int32 weight_packed packs 32/bits values
        if leaf in ("weight_scale", "weight_zero_point", "weight_g_idx", "weight_shape"):
            return 0
        if dtype == "I32" and leaf == "weight_packed":
            return n * 32 // bits
    if dtype == "U8":
        if name.endswith("_blocks"):  # MXFP4: two 4-bit values per byte
            return 2 * n
        if name.endswith("_scales"):  # MXFP4 block scales are not parameters
            return 0
        return None
    if dtype in ("I32", "I8", "U32", "I16"):  # GPTQ/AWQ-style packing: cannot count reliably
        return None
    return n


def tensor_group(name: str, nextn_from: int | None = None) -> str:
    """'vision' (not in a language GGUF), 'mtp' (multi-token-prediction head), 'lazy' (left on disk by llama.cpp)
    or 'language'. nextn_from: first NextN block index (= num_hidden_layers when num_nextn_predict_layers > 0)."""
    parts = name.split(".")
    if parts[0] in ("mtp", "mtp_dspark") or parts[:2] == ["model", "mtp"]:
        return "mtp"
    if nextn_from is not None:  # GLM-5.3: NextN blocks are layers.N, N >= n_layer (llama.cpp glm5-next.cpp is_nextn)
        idx = next((int(parts[i + 1]) for i, p in enumerate(parts[:-1]) if p == "layers" and parts[i + 1].isdigit()), None)
        if idx is not None and idx >= nextn_from:
            return "mtp"
    if any(p in ("visual", "vision_tower", "vision_model", "vision_embedder", "multi_modal_projector", "audio_tower", "embed_vision", "embed_audio") for p in parts):
        return "vision"
    # DeepSeek-V4.1: root vision.* / aligner.* / image_* go to the mmproj (llama.cpp conversion/deepseek41.py)
    # Nemotron VL/Omni: root mlp1.* / vision_projector.* / sound_encoder.* / sound_projection.* go to the mmproj (llama.cpp conversion/nemotron.py)
    if parts[0] in ("vision", "aligner", "mlp1", "vision_projector", "sound_encoder", "sound_projection",
                    # Mistral native names, Kimi K3 projector
                    "vision_encoder", "vision_language_adapter", "patch_merger", "pre_mm_projector_norm", "mm_projector") or name in ("image_start", "image_end", "image_newline"):
        return "vision"
    # DeepSeek-V4.1 Engram tables: TENSOR_READ_LAZY, read row by row from the mmapped file (src/models/deepseek41.cpp)
    if parts[-3:] == ["engram", "embed", "weight"]:
        return "lazy"
    # Qwen4 PLE n-gram shards: merged into one TENSOR_READ_LAZY per_layer_token_embd (src/models/qwen4exp.cpp)
    if len(parts) >= 3 and parts[-3] == "ngram_embedding" and parts[-2].startswith("shard_") and parts[-1] == "weight":
        return "lazy"
    return "language"


def count_parameters(headers: list[dict], quant: tuple = (None, None), nextn_from: int | None = None) -> tuple[int, int, list[str], dict[str, int]]:
    """(total, routed-expert, tensors with unknown packing, per-group counts). Routed experts = names with '.experts.'."""
    total = routed = 0
    unknown: list[str] = []
    groups = {"language": 0, "vision": 0, "mtp": 0, "lazy": 0}
    for header in headers:
        for name, info in header.items():
            if name == "__metadata__":
                continue
            n = tensor_param_count(name, info["dtype"], info["shape"], quant)
            if n is None:
                unknown.append(name)
                continue
            total += n
            group = tensor_group(name, nextn_from)
            groups[group] += n
            if ".experts." in name and group == "language":  # tower / MTP experts are off the decode path
                routed += n
    return total, routed, unknown, groups


def placement_counts(headers: list[dict], n_layers: int, quant: tuple = (None, None), nextn_from: int | None = None) -> tuple[list[int], int, int, int] | None:
    """Language params by llama.cpp placement: (per layer, embed_tokens, Gemma 4 embed_tokens_per_layer, final norm + lm_head);
    None if any tensor fits none."""
    layers, embed, ple, output = [0] * n_layers, 0, 0, 0
    for header in headers:
        for name, info in header.items():
            if name == "__metadata__" or tensor_group(name, nextn_from) != "language":
                continue
            n = tensor_param_count(name, info["dtype"], info["shape"], quant)
            parts = name.removesuffix("_packed").split(".")  # compressed-tensors weight_packed sits where weight would
            idx = next((int(parts[i + 1]) for i, p in enumerate(parts[:-1]) if p == "layers" and parts[i + 1].isdigit()), None)
            if n is None:
                return None
            if n == 0:  # quantization scales (e.g. lm_head.input_scale) hold no parameters
                continue
            if idx is not None and idx < n_layers:
                layers[idx] += n
            elif parts[-2:] == ["embed_tokens", "weight"] or name in ("embed.weight", "tok_embeddings.weight") or name.removeprefix("language_model.") == "backbone.embeddings.weight":
                embed += n
            elif parts[-2:] == ["embed_tokens_per_layer", "weight"]:
                ple += n  # Gemma 4 Per-Layer Embeddings: input tensor on the CPU, not duplicated (llama.cpp c09e86b gemma4.cpp L66)
            elif parts[-2:] in (["per_layer_model_projection", "weight"], ["per_layer_projection_norm", "weight"], ["lerope", "alpha"]) and n_layers:
                layers[0] += n  # created with layer index 0 (gemma4.cpp L67-68)
            elif name.removeprefix("language_model.") in ("lm_head.weight", "head.weight", "output.weight", "norm.weight", "model.norm.weight",
                                                          "model.output_attn_res_norm.weight", "model.output_attn_res_proj.weight",
                                                          "model.language_model.norm.weight", "backbone.norm_f.weight"):
                output += n
            elif name.startswith("model.language_model.hyper_connection_mixer."):
                output += n  # qwen4exp: final hyper-connection mixer = output_hc_* (LLM_TENSOR_LAYER_OUTPUT), no final norm
            else:
                return None
    return layers, embed, ple, output


def measured_head_dim(headers: list[dict], heads: int | None, kv: int | None) -> int | None:
    """head_dim from layer-0 attention weights: k_proj rows / kv, or fused qkv rows / (heads + 2 kv)."""
    for header in headers:
        for name, info in header.items():
            # linear_attn k_proj (Gated DeltaNet key_dim) is not the attention KV width
            # audio/vision towers have their own layers.0 attention (Nemotron Omni sound_encoder)
            if (name == "__metadata__" or ".layers.0." not in f".{name}" or re.search(r"vision|visual|linear_attn|indexer", name)
                    or tensor_group(name) != "language"):
                continue
            rows = info["shape"][0] if info["shape"] else 0
            # compressed-tensors weight_packed packs along the input dim, so its rows are the k_proj output rows.
            if re.search(r"\.(k_proj|wk|key)\.weight(_packed)?$", name) and kv:
                return rows // kv if rows % kv == 0 else None
            if name.endswith(".qkv_proj.weight") and kv and heads:
                g = heads + 2 * kv
                return rows // g if rows % g == 0 else None
    return None


def nemotron_blocks(tc: dict) -> list[str] | None:
    """nemotron_h block kinds (mamba / attention / moe / mlp) from hybrid_override_pattern or layers_block_type;
    None when absent, unknown or the wrong length (llama.cpp conversion/nemotron.py reads the same two keys)."""
    raw = tc.get("hybrid_override_pattern") or tc.get("layers_block_type")
    if not raw or len(raw) != tc.get("num_hidden_layers"):
        return None
    if isinstance(raw, str):
        names = {"M": "mamba", "*": "attention", "E": "moe", "-": "mlp"}
    else:
        names = {"mamba": "mamba", "linear_attention": "mamba", "attention": "attention",
                 "full_attention": "attention", "moe": "moe", "mlp": "mlp"}
    out = [names.get(b) for b in raw]
    return None if None in out else out


def classify_attention(tc: dict) -> str:
    if tc.get("compress_ratios"):  # DeepSeek-V4 / V4.1
        return "compressed"
    if tc.get("kv_lora_rank") is not None:
        return "mla"
    if any(t != "full_attention" for t in tc.get("layer_types") or []):
        return "hybrid"
    if tc.get("hybrid_override_pattern") or tc.get("layers_block_type"):  # nemotron_h Mamba2 hybrid
        return "hybrid"
    heads = tc.get("num_attention_heads")
    kv = tc.get("num_key_value_heads", heads)
    if heads is None:
        return "unknown"
    return "mha" if kv == heads else ("mqa" if kv == 1 else "gqa")


def extract(cfg: dict, headers: list[dict]) -> tuple[dict, dict, list[str]]:
    """Return (field values, architecture, issues) recomputed from config + headers."""
    tc = language_config(cfg)
    if tc.get("model_type") == "qwen3_next" and not tc.get("layer_types") and tc.get("full_attention_interval"):
        # Qwen3NextConfig: every interval-th layer (1-based) is full attention, the rest Gated DeltaNet.
        k = tc["full_attention_interval"]
        tc = {**tc, "layer_types": ["full_attention" if i % k == k - 1 else "linear_attention" for i in range(tc["num_hidden_layers"])]}
    issues: list[str] = []
    v: dict = {}
    if tc.get("model_type") == "nemotron_h" and tc.get("num_hidden_layers") is None:
        # transformers NemotronHConfig.num_hidden_layers is a property: len(layers_block_type).
        raw = tc.get("hybrid_override_pattern") or tc.get("layers_block_type")
        if raw:
            tc = {**tc, "num_hidden_layers": len(raw)}
    if tc.get("model_type") == "nemotron_h":
        blocks = nemotron_blocks(tc)
        if blocks is None:
            issues.append("nemotron_h: block pattern missing, unknown or wrong length")
        else:
            v["layer_types"] = blocks
        for key in ("mamba_num_heads", "mamba_head_dim", "ssm_state_size", "conv_kernel", "n_groups"):
            if tc.get(key) is not None:
                v[key] = tc[key]
    for key in ("num_hidden_layers", "hidden_size", "num_attention_heads", "vocab_size", "torch_dtype",
                "tie_word_embeddings", "kv_lora_rank", "qk_rope_head_dim", "layer_types", "num_experts_per_tok",
                "index_head_dim", "linear_conv_kernel_dim", "linear_num_key_heads", "linear_key_head_dim",
                "linear_num_value_heads", "linear_value_head_dim", "global_head_dim", "num_global_key_value_heads",
                "attention_k_eq_v", "num_kv_shared_layers", "mamba_ssm_dtype", "compress_ratios", "kv_source_layer_ids",
                "kv_source_layers", "num_nextn_predict_layers"):
        if tc.get(key) is not None:
            v[key] = tc[key]
    if set(tc.get("indexer_types") or []) - {"full"}:
        v["indexer_types"] = tc["indexer_types"]
    if tc.get("index_kpool") is not None:  # GLM5-Next k-pool indexer
        v["index_kpool"] = tc["index_kpool"]
    lin = tc.get("linear_attn_config")
    if isinstance(lin, dict) and all(lin.get(k) for k in ("num_heads", "head_dim", "short_conv_kernel_size")):
        # KDA: same state as Gated DeltaNet with as many key heads as value heads (llama.cpp llama-hparams.cpp)
        v.update(linear_conv_kernel_dim=lin["short_conv_kernel_size"], linear_num_key_heads=lin["num_heads"],
                 linear_key_head_dim=lin["head_dim"], linear_num_value_heads=lin["num_heads"], linear_value_head_dim=lin["head_dim"])
    if tc.get("indexer_head_dim") is not None:  # Qwen4 QSA names the DSA index_head_dim differently
        v["index_head_dim"] = tc["indexer_head_dim"]
        if tc.get("indexer_compress_ratio") is not None:
            v["indexer_compress_ratio"] = tc["indexer_compress_ratio"]
    if "torch_dtype" not in v and tc.get("dtype") is not None:  # transformers >= 4.56 renamed torch_dtype
        v["torch_dtype"] = tc["dtype"]
    if tc.get("model_type") == "kimi_linear" and isinstance(lin, dict) and "layer_types" not in v:
        # Kimi: 1-based lists of KDA and full-attention layers; K3.1 adds a DSA indexer on the full ones.
        kinds = {**{i: "linear_attention" for i in lin.get("kda_layers") or []}, **{i: "full_attention" for i in lin.get("full_attn_layers") or []}}
        if set(kinds) == set(range(1, v["num_hidden_layers"] + 1)):
            v["layer_types"] = [kinds[i] for i in sorted(kinds)]
        else:
            issues.append("kimi_linear: KDA + full-attention lists do not cover the layers")
        if (tc.get("dsa_config") or {}).get("index_head_dim"):
            v["index_head_dim"] = tc["dsa_config"]["index_head_dim"]
    if "num_experts_per_tok" not in v and tc.get("num_experts_per_token"):  # Kimi
        v["num_experts_per_tok"] = tc["num_experts_per_token"]
    if "num_experts_per_tok" not in v and tc.get("top_k_experts"):  # Gemma 4
        v["num_experts_per_tok"] = tc["top_k_experts"]
    if "tie_word_embeddings" not in v and cfg.get("tie_word_embeddings") is not None:
        v["tie_word_embeddings"] = cfg["tie_word_embeddings"]
    heads = tc.get("num_attention_heads")
    v["num_key_value_heads"] = tc.get("num_key_value_heads", heads)
    if tc.get("max_position_embeddings") is not None:
        v["max_context"] = tc["max_position_embeddings"]
    if tc.get("sliding_window") and tc.get("use_sliding_window", True) is not False:
        v["sliding_window"] = tc["sliding_window"]
    experts = next((tc[k] for k in ("num_experts", "n_routed_experts", "num_local_experts") if tc.get(k)), None)
    if experts:
        v["num_experts"] = experts

    measured = measured_head_dim(headers, heads, v["num_key_value_heads"])
    if v.get("kv_lora_rank") is not None and not tc.get("head_dim"):
        pass  # MLA: head_dim unused; GLM5-Next writes 0 and its layer-0 k_proj belongs to a KDA layer
    elif tc.get("head_dim") is not None:
        v["head_dim"] = tc["head_dim"]
        if measured is not None and measured != tc["head_dim"]:
            issues.append(f"config head_dim {tc['head_dim']} != tensor-measured {measured}")
    elif measured is not None:
        v["head_dim"] = measured

    quant = quant_format(cfg)
    nextn_from = tc.get("num_hidden_layers") if tc.get("num_nextn_predict_layers") else None
    total, routed, unknown, groups = count_parameters(headers, quant, nextn_from)
    if unknown:
        issues.append(f"{len(unknown)} tensors with unknown packing (e.g. {unknown[0]}); params not checked")
    elif total:
        v["params_total"] = total
        if groups["vision"] or groups["mtp"] or groups["lazy"]:
            v["params_language"] = groups["language"]
        if groups["mtp"]:
            v["params_mtp"] = groups["mtp"]
        placed = placement_counts(headers, v.get("num_hidden_layers") or 0, quant, nextn_from)
        if placed:
            v["params_per_layer"], v["params_embedding"], ple, v["params_output"] = placed
            if ple:
                v["params_embedding_per_layer"] = ple
        k = v.get("num_experts_per_tok")
        if experts and experts > 1 and k and routed:
            v["params_active"] = round(groups["language"] - routed * (1 - k / experts))
    arch = {"model_type": tc.get("model_type") or cfg.get("model_type"), "attention": classify_attention(tc)}
    return v, arch, issues


def compare(record: dict, values: dict, arch: dict, issues: list[str], source_url: str) -> dict:
    fields, missing, wrong = {}, [], []
    for name, f in sourced_fields(record):
        if f.get("status") in ("candidate", "deprecated") or f.get("value") is None:
            continue
        got = values.get(name)
        ok = name in values and got == f["value"]
        fields[name] = {"file_value": f["value"], "extracted": got, "match": ok, "source_url": source_url}
        if not ok:
            (missing if name not in values else wrong).append(name)
    issues = list(issues)
    for key, got in arch.items():
        want = record.get("architecture", {}).get(key)
        if want != got:
            issues.append(f"architecture.{key}: file {want!r} vs recomputed {got!r}")
            wrong.append(f"architecture.{key}")
    if missing:
        issues.append(f"not recomputable here, needs the data-verifier agent: {', '.join(missing)}")
    verdict = "disagree" if wrong else ("partial" if missing or issues else "agree")
    return {"record": None, "verifier": "tools/verify_hf.py", "date": date.today().isoformat(),
            "verdict": verdict, "fields": fields, "issues": issues}


# ---------------------------------------------------------------- network

def _open(url: str, rng: str | None = None):
    h = {"User-Agent": "fitlens-verify/1.0"}
    if os.environ.get("HF_TOKEN"):
        h["Authorization"] = f"Bearer {os.environ['HF_TOKEN']}"
    if rng:
        h["Range"] = rng
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=60)


def fetch_json(url: str):
    with _open(url) as r:
        return json.load(r)


def read_header(url: str) -> dict:
    with _open(url, "bytes=0-7") as r:
        size = struct.unpack("<Q", r.read(8))[0]
    if size > 100_000_000:
        raise ValueError(f"safetensors header too large at {url}")
    with _open(url, f"bytes=8-{7 + size}") as r:
        return json.loads(r.read())


def weight_files(repo: str, rev: str) -> list[str]:
    info = fetch_json(f"{HUB}/api/models/{repo}/revision/{rev}")
    names = [s["rfilename"] for s in info.get("siblings", [])]
    if "model.safetensors.index.json" in names:
        index = fetch_json(f"{HUB}/{repo}/resolve/{rev}/model.safetensors.index.json")
        return sorted(set(index["weight_map"].values()))
    # Top-level shards only: skips duplicates such as consolidated.safetensors or original/ copies.
    top = sorted(n for n in names if n.endswith(".safetensors") and "/" not in n)
    # Mistral Large 4 ships only the consolidated files.
    return [n for n in top if not n.startswith("consolidated")] or top


def verify(path: Path) -> dict:
    record = load_json(path)
    repo, rev = record["id"], record["revision"]
    info = fetch_json(f"{HUB}/api/models/{repo}/revision/{rev}")
    cfg = fetch_json(f"{HUB}/{repo}/resolve/{rev}/config.json")
    headers = [read_header(f"{HUB}/{repo}/resolve/{rev}/{f}") for f in weight_files(repo, rev)]
    values, arch, issues = extract(cfg, headers)
    if info.get("sha") != rev:
        issues.append(f"Hub returned sha {info.get('sha')} for pinned revision {rev}")
        arch["revision"] = info.get("sha")
    report = compare(record, values, {k: v for k, v in arch.items() if k != "revision"}, issues,
                     f"{HUB}/{repo}/tree/{rev}")
    # The Hub API skips some tensors (e.g. FP8 weight_scale_inv), so a gap is reported, not judged.
    api_total = (info.get("safetensors") or {}).get("total")
    if api_total and values.get("params_total") and values["params_total"] != api_total:
        report["notes"] = [f"params_total {values['params_total']} vs Hub API {api_total} "
                           f"({(values['params_total'] - api_total) / api_total:+.3%})"]
    if "revision" in arch:
        report["verdict"] = "disagree"
    report["record"] = path.resolve().relative_to(ROOT).as_posix()
    return report


def main() -> int:
    if len(sys.argv) < 2:
        print(__doc__, file=sys.stderr)
        return 2
    worst = 0
    for arg in sys.argv[1:]:
        path = Path(arg).resolve()
        rel = path.relative_to(ROOT).as_posix()
        if not rel.startswith("data/models/"):
            print(f"skip {rel}: only data/models profiles are checked here", file=sys.stderr)
            continue
        report = verify(path)
        out = ROOT / "reports" / "verification" / f"models--{path.stem}.json"
        out.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"{report['verdict']:9} {rel}" + "".join(f"\n          - {i}" for i in report["issues"]))
        worst = max(worst, report["verdict"] != "agree")
    return worst


if __name__ == "__main__":
    sys.exit(main())
