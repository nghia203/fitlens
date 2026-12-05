"""Offline tests for tools/accuracy.py wiring (no node, no real data)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import accuracy  # noqa: E402

MODEL = {"attention": "gqa", "num_hidden_layers": 2, "num_key_value_heads": 2, "head_dim": 4, "params_total": 1e9}
RULES = {"datasets": {"benchmarks": {"use_in_efficiency_factor_when": {"min_samples": 3, "max_spread_pct": 15}}}}


def write(folder: Path, rec: dict) -> Path:
    p = folder / f"{rec['id']}.json"
    p.write_text(json.dumps(rec))
    return p


def bench(bid: str, tps: float, quant: str = "Q4_0") -> dict:
    return {"id": bid, "status": "provisional", "hardware_id": "hw", "model_ref": "org/m",
            "quant": quant, "runtime": {"name": "llama.cpp"}, "metrics": {"decode_tokens_per_s": tps}}


class TypeScriptSeesReferencedModels(unittest.TestCase):
    def test_ref_case_is_sent_to_typescript_resolved(self):
        case = {"id": "mem-ref", "kind": "memory", "status": "candidate", "tolerance_pct": 25, "sources": [],
                "input": {"model": {"ref": "org/m"}, "context_tokens": 8},
                "expected": {"metric": "kv_cache_bytes", "value": 256, "unit": "B"}}
        with tempfile.TemporaryDirectory() as d:
            path = write(Path(d), case)
            sent = []
            with mock.patch.object(accuracy, "iter_data_files", lambda ds=None: [path]), \
                 mock.patch.object(accuracy, "resolve_model", lambda ref: dict(MODEL)), \
                 mock.patch.object(accuracy, "run_ts", lambda jobs: sent.extend(jobs) or {}), \
                 mock.patch.object(sys, "argv", ["accuracy.py", "--kind", "memory", "-q"]):
                accuracy.main()
        self.assertEqual(len(sent), 1)
        self.assertEqual(sent[0]["input"]["model"], MODEL)


class LeaveOneOut(unittest.TestCase):
    def efficiency(self, others: list[float], own: float, other_quant: list[float] = ()) -> float | None:
        case = {"input": {"benchmark_id": "own", "hardware_id": "hw", "runtime": "llama-cpp", "quant": "Q4_0"},
                "expected": {"value": own}}
        with tempfile.TemporaryDirectory() as d:
            paths = [write(Path(d), bench(f"b{i}", t)) for i, t in enumerate(others)] + [write(Path(d), bench("own", own))]
            paths += [write(Path(d), bench(f"q{i}", t, "F16")) for i, t in enumerate(other_quant)]
            with mock.patch.object(accuracy, "iter_data_files", lambda ds=None: paths), \
                 mock.patch.object(accuracy, "resolve_model", lambda ref: dict(MODEL)), \
                 mock.patch.object(accuracy, "resolve_bpw", lambda q: 8.0), \
                 mock.patch.object(accuracy, "resolve_bandwidth", lambda hw: 1.0):  # upper bound = 1 tok/s
                return accuracy.efficiency_leave_one_out(case, RULES)

    def test_own_benchmark_excluded_by_id(self):
        # The own measurement (0.5) is an outlier; if it leaked in, spread > 15% -> None.
        self.assertAlmostEqual(self.efficiency([0.90, 0.92, 0.94], own=0.5), 0.92)

    def test_other_benchmark_with_same_value_is_kept(self):
        self.assertAlmostEqual(self.efficiency([0.90, 0.92, 0.92], own=0.92), 0.92)
        self.assertIsNone(self.efficiency([0.92, 0.90], own=0.92))  # only 2 others -> not enough

    def test_other_quant_excluded(self):
        # F16 ratios would both add samples and blow the spread; they must be ignored.
        self.assertAlmostEqual(self.efficiency([0.45, 0.46, 0.47], own=0.45, other_quant=[0.69, 0.70]), 0.46)
        self.assertIsNone(self.efficiency([0.45, 0.46], own=0.45, other_quant=[0.69, 0.70, 0.71]))


if __name__ == "__main__":
    unittest.main()
