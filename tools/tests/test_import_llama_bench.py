import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from import_llama_bench import build_record, split_gguf_name  # noqa: E402
from validate_data import build_validators  # noqa: E402


def row(n_prompt, n_gen, ts):
    return {"build_commit": "abc1234", "build_number": 7000, "cpu_info": "Intel Xeon Platinum 8370C",
            "model_filename": "Qwen3.6-35B-A3B-UD-Q4_K_M.gguf", "model_type": "qwen35moe 35B.A3B Q4_K - Medium", "n_threads": 4, "n_gpu_layers": 0, "n_prompt": n_prompt,
            "n_gen": n_gen, "avg_ts": ts, "stddev_ts": 0.5, "samples_ts": [ts] * 5}


class BuildRecord(unittest.TestCase):
    def test_pp_and_tg_rows_merge_into_valid_record(self):
        rec = build_record([row(512, 0, 60.123), row(0, 128, 9.876)], "azure-e4s-v5", ["Qwen/Qwen3.6-35B-A3B"],
                           "reports/runs/x/llama-2-7b-Q4_0.json", "2026-12-07")
        self.assertEqual(rec["id"], "azure-e4s-v5-qwen3-6-35b-a3b-ud-q4-k-m")
        self.assertEqual(rec["metrics"], {"prefill_tokens_per_s": 60.12, "decode_tokens_per_s": 9.88})
        self.assertEqual(rec["runtime"]["flags"], "llama-bench -m Qwen3.6-35B-A3B-UD-Q4_K_M.gguf -p 512 -n 128 -r 5 -ngl 0")
        errors = list(build_validators()["benchmarks"].iter_errors(rec))
        self.assertEqual(errors, [], json.dumps(rec, indent=1))
        self.assertEqual(rec["model_ref"], "Qwen/Qwen3.6-35B-A3B")
        self.assertEqual(rec["quant"], "UD-Q4_K_M")

    def test_gguf_name(self):
        self.assertEqual(split_gguf_name("/x/Qwen3.5-9B-Q8_0.gguf"), ("Qwen3.5-9B", "Q8_0"))
        with self.assertRaises(ValueError):
            split_gguf_name("model.gguf")


if __name__ == "__main__":
    unittest.main()
