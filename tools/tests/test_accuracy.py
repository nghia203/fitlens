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
RULES = {"datasets": {"benchmarks": {"use_in_decode_fit_when": {"min_samples": 4, "min_distinct_bandwidths": 3, "pool_builds_within": 30}}}}


def write(folder: Path, rec: dict) -> Path:
    p = folder / f"{rec['id']}.json"
    p.write_text(json.dumps(rec))
    return p


def bench(bid: str, bw: float, tps: float, quant: str = "Q4_0", version: str = "b1550 (commit 8e672ef)") -> dict:
    # hardware_id carries the bandwidth so the mocked resolve_bandwidth can read it back
    return {"id": bid, "status": "provisional", "hardware_id": str(bw), "model_ref": "org/m",
            "quant": quant, "runtime": {"name": "llama.cpp", "version": version}, "metrics": {"decode_tokens_per_s": tps}}


def tps(bw: float, a: float = 1.2, b_s: float = 0.005) -> float:
    return 1 / (a * 1e9 / (bw * 1e9) + b_s)  # 1e9 weight bytes per token (1e9 params at 8 bpw)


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
    def fit(self, benches: list[dict], own: dict, group=lambda hw: ("apple", "apple_silicon")) -> dict | None:
        case = {"input": {"benchmark_id": own["id"]}, "expected": {"value": own["metrics"]["decode_tokens_per_s"]}}
        with tempfile.TemporaryDirectory() as d:
            paths = [write(Path(d), b) for b in benches + [own]]
            with mock.patch.object(accuracy, "iter_data_files", lambda ds=None: paths), \
                 mock.patch.object(accuracy, "resolve_model", lambda ref: dict(MODEL)), \
                 mock.patch.object(accuracy, "resolve_bpw", lambda q: 8.0), \
                 mock.patch.object(accuracy, "hardware_group", group), \
                 mock.patch.object(accuracy, "resolve_bandwidth", float):
                return accuracy.decode_fit_leave_one_out(case, RULES)

    def others(self, bws=(50, 100, 200, 400), **kw) -> list[dict]:
        return [bench(f"b{bw}", bw, tps(bw), **kw) for bw in bws]

    def test_recovers_a_and_b_and_excludes_own(self):
        # The own measurement is a 2x outlier; if it leaked in, a and b_s would move.
        fit = self.fit(self.others(), own=bench("own", 800, tps(800) * 2))
        self.assertAlmostEqual(fit["a"], 1.2)
        self.assertAlmostEqual(fit["b_s"], 0.005)

    def test_one_slow_benchmark_does_not_move_the_fit(self):
        others = self.others((50, 100, 200, 400, 600)) + [bench("slow", 150, tps(150) * 0.6)]
        fit = self.fit(others, own=bench("own", 800, tps(800)))
        self.assertAlmostEqual(fit["a"], 1.2)
        self.assertAlmostEqual(fit["b_s"], 0.005)

    def test_other_vendor_excluded(self):
        # Same kind, other vendor (odd bandwidths here): another backend (ROCm vs CUDA), not pooled.
        noise = [bench(f"amd{bw}", bw, tps(bw, a=2)) for bw in (51, 101, 301)]
        group = lambda hw: ("amd" if float(hw) % 2 else "nvidia", "discrete_gpu")
        fit = self.fit(self.others() + noise, own=bench("own", 800, tps(800)), group=group)
        self.assertAlmostEqual(fit["a"], 1.2)

    def test_needs_enough_samples_and_bandwidths(self):
        self.assertIsNone(self.fit(self.others((50, 100, 200)), own=bench("own", 800, tps(800))))
        self.assertIsNone(self.fit(self.others((100, 100, 200, 200)), own=bench("own", 800, tps(800))))

    def test_other_quant_and_build_excluded(self):
        noise = [bench(f"q{bw}", bw, tps(bw, a=3), quant="F16") for bw in (50, 100)]
        noise += [bench(f"v{bw}", bw, tps(bw, b_s=0.0), version="b1600 (commit x)") for bw in (50, 100)]
        fit = self.fit(self.others() + noise, own=bench("own", 800, tps(800)))
        self.assertAlmostEqual(fit["a"], 1.2)

    def test_nearby_builds_pooled(self):
        others = [bench(f"b{bw}", bw, tps(bw), version=v) for bw, v in
                  ((50, "b1555 (commit a)"), (100, "b1560 (commit b)"), (200, "b1575 (commit c)"), (400, "b1550 (commit d)"))]
        self.assertAlmostEqual(self.fit(others, own=bench("own", 800, tps(800)))["a"], 1.2)
        self.assertFalse(accuracy.same_build({"name": "llama.cpp", "version": "commit x"},
                                             {"name": "llama.cpp", "version": "commit y"}, 30))


class Regression(unittest.TestCase):
    def test_memory_and_speed_both_gated(self):
        base = {"memory_median_error_pct": 1.0, "speed_median_error_pct": 4.0}
        self.assertEqual(accuracy.regressions({"memory_median_error_pct": 1.5, "speed_median_error_pct": 5.0}, base, 1.0), [])
        out = accuracy.regressions({"memory_median_error_pct": 2.5, "speed_median_error_pct": 5.5}, base, 1.0)
        self.assertEqual([m.split()[0] for m in out], ["memory", "speed"])

    def test_empty_baseline_gates_nothing(self):
        self.assertEqual(accuracy.regressions({"speed_median_error_pct": 50.0}, {"speed_median_error_pct": None}, 1.0), [])


if __name__ == "__main__":
    unittest.main()
