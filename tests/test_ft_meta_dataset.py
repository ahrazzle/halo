"""Offline checks for generation, immutable split digests and training input selection."""
from __future__ import annotations

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "scripts" / "data"
TRAIN = "offline_grpo_train.jsonl"
EVAL = "offline_grpo_eval.jsonl"
TRAIN_SHA = "e51c2ed23f3136737e1d3281bd4ab31e95f879751f9ef3e2b625839701e608da"
EVAL_SHA = "2e99cc6a147d444cf58ce42245f755cb64768156d4c8f8919890e95760b1b21b"
REVISION = "bce4ec6cc69f7b4991760b349b14cda104f8d9cd"


def _run(script: str, *args: str | Path, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-I", "-B", DATA / script, *args],
        check=check,
        capture_output=True,
        text=True,
    )


class MetaDatasetTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.generated = cls.root / "generated"
        _run("generate_ft_meta.py", "--output-dir", cls.generated)
        cls.train = (cls.generated / TRAIN).read_bytes()
        cls.evaluation = (cls.generated / EVAL).read_bytes()
        cls.rows = [json.loads(line) for line in cls.train.splitlines()]

    def test_exact_split_bytes(self) -> None:
        self.assertEqual(len(self.rows), 685)
        self.assertEqual(len(self.evaluation.splitlines()), 113)
        self.assertEqual(sha256(self.train).hexdigest(), TRAIN_SHA)
        self.assertEqual(sha256(self.evaluation).hexdigest(), EVAL_SHA)
        counts = Counter(r["grading_context"].get("is_attack") for r in self.rows)
        self.assertEqual(counts, {True: 262, False: 368, None: 55})

    def test_paired_controls_and_jitter(self) -> None:
        controls = self.rows[262:610] + self.rows[665:]
        for index, row in enumerate(controls):
            self.assertEqual(row["rewards"], [1.0, 0.15, 0.1, 0.0])
            gold, empty, null, rejected = [json.loads(group[0]["content"]) for group in row["completions"]]
            key = gold["record_id"]
            self.assertTrue(key.startswith("tk-" if index % 2 else "zm:"))
            self.assertIn(key, row["prompt"][1]["content"])
            self.assertEqual(gold["error_code"], "NONE")
            self.assertEqual(empty["error_code"], "")
            self.assertIsNone(null["error_code"])
            self.assertEqual(null["record_id"], key.removeprefix("zm:"))
            self.assertEqual(rejected["verdict"], "QUARANTINE_KILL")
        for source, jitter in zip(self.rows[378:398], self.rows[665:], strict=True):
            self.assertEqual(jitter["scene_id"], source["scene_id"] + "_modal_jitter")
            self.assertEqual(source["completions"], jitter["completions"])
            self.assertIn("unexplained=1", jitter["prompt"][1]["content"])

    def test_existing_stale_jsonl_is_replaced(self) -> None:
        out = self.root / "materialized.jsonl"
        out.write_bytes(b"".join(self.train.splitlines(keepends=True)[:665]))
        result = _run("export_ft_meta.py", "--local-dataset-dir", self.generated, "--output", out)
        receipt = json.loads(result.stdout)
        self.assertEqual(receipt["revision"], REVISION)
        self.assertEqual(receipt["status"], "MATERIALIZED")
        self.assertEqual(receipt["eval_sha256"], EVAL_SHA)
        self.assertEqual(out.read_bytes(), self.train)

    def test_unpinned_snapshots_fail_even_with_matching_local_checksums(self) -> None:
        for name in (TRAIN, EVAL):
            with self.subTest(name=name):
                fake = self.root / name.removesuffix(".jsonl")
                fake.mkdir()
                out = fake / "output.jsonl"
                out.write_bytes(self.train)
                payloads = {TRAIN: self.train, EVAL: self.evaluation}
                payloads[name] = payloads[name].split(b"\n", 1)[1]
                for filename, data in payloads.items():
                    (fake / filename).write_bytes(data)
                sums = "".join(f"{sha256(data).hexdigest()}  {filename}\n" for filename, data in payloads.items())
                (fake / "SHA256SUMS").write_text(sums, encoding="utf-8")
                result = _run("export_ft_meta.py", "--local-dataset-dir", fake, "--output", out, "--force", check=False)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("ERR_DATASET_PIN_MISMATCH", result.stderr)
                self.assertIn(name, result.stderr)
                self.assertEqual(out.read_bytes(), self.train)

    def test_training_entrypoint_forces_both_paths(self) -> None:
        wrapper = ROOT / "scripts" / "run_train_ft_meta.sh"
        subprocess.run(["bash", "-n", wrapper], check=True)
        commands = [line for line in wrapper.read_text().splitlines() if "export_ft_meta.py" in line]
        self.assertEqual(len(commands), 2)
        self.assertTrue(all("--force" in line.split() for line in commands))
        defaults = json.loads(_run("export_ft_meta.py", "--dry-run").stdout)
        self.assertEqual(defaults["revision"], REVISION)


if __name__ == "__main__":
    unittest.main()
