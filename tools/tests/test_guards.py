"""Tests for the checks that keep unverified values out of `verified` (offline)."""
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(TOOLS))
from common import load_policy  # noqa: E402
from common import verification_agrees  # noqa: E402

HOOK = TOOLS.parent / ".claude" / "hooks" / "guard_verified.py"


def record(value, status="provisional"):
    return {"fields": {"memory_bandwidth_gbs": {"value": value, "status": status, "method": "vendor_spec"}}}


REPORT = {"verdict": "agree", "fields": {"memory_bandwidth_gbs": {"file_value": 3350, "match": True}}}


class VerificationAgrees(unittest.TestCase):
    def test_report_for_current_value(self):
        self.assertTrue(verification_agrees(record(3350), REPORT))

    def test_stale_report_does_not_cover_new_value(self):
        self.assertFalse(verification_agrees(record(3400), REPORT))

    def test_disagree_or_missing(self):
        self.assertFalse(verification_agrees(record(3350), {**REPORT, "verdict": "partial"}))
        self.assertFalse(verification_agrees(record(3350), None))

    def test_candidate_fields_are_not_required(self):
        self.assertTrue(verification_agrees(record(None, "candidate"), {"verdict": "agree", "fields": {}}))


class GuardVerifiedHook(unittest.TestCase):
    def run_hook(self, root: Path, content: str) -> str:
        event = {"tool_name": "Write", "cwd": str(root),
                 "tool_input": {"file_path": str(root / "data/hardware/x.json"), "content": content}}
        env = {**os.environ, "CLAUDE_PROJECT_DIR": str(root)}
        env.pop("FITLENS_ALLOW_VERIFIED_EDIT", None)
        return subprocess.run([sys.executable, str(HOOK)], input=json.dumps(event), env=env,
                              capture_output=True, text=True, check=True).stdout

    def test_two_step_broken_json_bypass_is_denied(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "data/hardware").mkdir(parents=True)
            f = root / "data/hardware/x.json"
            f.write_text(json.dumps(record(3350, "verified")))
            subprocess.run(["git", "init", "-q"], cwd=root, check=True)
            subprocess.run(["git", "add", "."], cwd=root, check=True)
            subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "x"], cwd=root, check=True)

            self.assertIn("deny", self.run_hook(root, "{broken"))           # step 1: broken JSON
            f.write_text("{broken")                                          # as if step 1 got through
            self.assertIn("deny", self.run_hook(root, json.dumps(record(9999, "verified"))))  # step 2
            self.assertEqual("", self.run_hook(root, json.dumps(record(3350, "verified"))))   # repair is allowed


class PolicyKeys(unittest.TestCase):
    def test_plausibility_keys_are_real_fields(self):
        schemas = TOOLS.parent / "data" / "schema"
        for ds, ranges in load_policy()["plausibility"].items():
            schema = (schemas / {"hardware": "hardware.schema.json", "models": "model.schema.json"}[ds]).read_text()
            for name in ranges:
                self.assertIn(f'"{name}"', schema, f"plausibility.{ds}.{name} is not a field in the schema")


if __name__ == "__main__":
    unittest.main()


class RenameIsADeletion(unittest.TestCase):
    def test_renamed_record_reports_the_old_path_deleted(self):
        import diff_guard
        with tempfile.TemporaryDirectory() as d:
            run = lambda *a: subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@t", *a], cwd=d, check=True, capture_output=True)
            run("init", "-q", "-b", "main")
            Path(d, "data/hardware").mkdir(parents=True)
            Path(d, "data/hardware/a.json").write_text('{"id": "a", "fields": {"x": {"value": 1}}}\n')
            run("add", ".")
            run("commit", "-qm", "a")
            run("checkout", "-qb", "pr")
            run("mv", "data/hardware/a.json", "data/hardware/b.json")
            run("commit", "-qm", "rename")
            old_root, diff_guard.ROOT = diff_guard.ROOT, Path(d)
            try:
                files = dict(diff_guard.changed("main"))
            finally:
                diff_guard.ROOT = old_root
        self.assertEqual(files.get("data/hardware/a.json"), "D")


class IndependentSources(unittest.TestCase):
    def test_two_pages_of_one_vendor_are_not_independent(self):
        from promote import independent_sources
        src = lambda *urls: {"method": "vendor_spec", "sources": [{"url": u} for u in urls]}
        self.assertFalse(independent_sources(src("https://www.apple.com/a", "https://support.apple.com/b")))
        self.assertTrue(independent_sources(src("https://www.apple.com/a", "https://www.anandtech.com/b")))
