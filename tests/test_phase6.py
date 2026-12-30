import dataclasses
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from gguf_fixture import gguf_bytes
from neutronstar import compress, data, gguf
from neutronstar.config import load_config

ROOT = Path(__file__).resolve().parents[1]
TESTS = ROOT / "tests"
CONVERT = [sys.executable, str(TESTS / "fake_convert.py")]
QUANTIZE = [sys.executable, str(TESTS / "fake_quantize.py")]
SERVER = [sys.executable, str(TESTS / "fake_server.py")]
RAW = "data/raw/fictionalqa"


class Phase6Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copytree(ROOT / "configs", self.root / "configs")
        raw = self.root / RAW
        raw.mkdir(parents=True)
        docs = [{"fiction_id": f"d{i}", "fiction": f"Town {i} opened in {2000 + i}.", "event_id": "e", "style": "s"}
                for i in range(20)]
        qa = [{"question_id": f"q{i}", "fiction_id": f"d{i}", "question": f"When did town {i} open?",
               "natural_answer": str(2000 + i), "duplicate_root": f"q{i}"} for i in range(20)]
        for name, rows in (("fictions", docs), ("fict_qa", qa)):
            (raw / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.config = load_config(self.root)
        data.write(self.root / "data/processed/fictionalqa",
                   data.build(self.root, "fictionalqa", RAW, self.config.seed))
        self.model_dir = self.root / "saved"
        self.model_dir.mkdir()
        (self.model_dir / "config.json").write_text("{}")

    def quantized(self, levels=("Q8_0", "Q4_K_M")):
        return compress.quantize(self.root, "fictionalqa", "t", self.model_dir, CONVERT, QUANTIZE, list(levels))

    def test_gguf_description(self):
        path = self.root / "x.gguf"
        path.write_bytes(gguf_bytes([(3, 4), (5,)], architecture="llama"))
        self.assertEqual(gguf.describe(path), {"parameters": 17, "architecture": "llama", "name": "test"})

    def test_quantize_sizes_and_skip_existing(self):
        files = self.quantized()["files"]
        self.assertGreater(files["f16"]["bytes"], files["Q8_0"]["bytes"])
        self.assertGreater(files["Q8_0"]["bytes"], files["Q4_K_M"]["bytes"])
        self.assertEqual(files["Q4_K_M"]["parameters"], 17)
        marker = self.root / "models/fictionalqa/t-gguf/Q4_K_M.gguf"
        stamp = marker.stat().st_mtime_ns
        self.quantized()
        self.assertEqual(marker.stat().st_mtime_ns, stamp)

    def test_quantize_errors_are_clear(self):
        with self.assertRaisesRegex(ValueError, "unknown quantization"):
            compress.quantize(self.root, "fictionalqa", "t", self.model_dir, CONVERT, QUANTIZE, ["Q99"])
        with self.assertRaisesRegex(ValueError, "no config.json"):
            compress.quantize(self.root, "fictionalqa", "t", self.root, CONVERT, QUANTIZE, ["Q8_0"])
        broken = self.root / "bad-model"
        broken.mkdir()
        (broken / "config.json").write_text("{}")
        with self.assertRaisesRegex(compress.ToolError, "exploded"):
            compress.quantize(self.root, "fictionalqa", "u", broken, CONVERT, QUANTIZE, ["Q8_0"])
        with self.assertRaisesRegex(ValueError, "not found"):
            compress.find_tool(self.root, "llama-server")

    def test_report_select_package_and_check(self):
        self.quantized()
        result = compress.report(self.root, self.config, "fictionalqa", "t", SERVER, limit=4)
        self.assertEqual([e["level"] for e in result["levels"]], ["f16", "Q8_0", "Q4_K_M"])
        self.assertTrue(all(e["retention_vs_f16"] == 1.0 for e in result["levels"]))
        self.assertTrue((self.root / "results/compression/fictionalqa-t.csv").is_file())
        self.assertIn("Q4_K_M", compress.table(result))
        manifest = compress.select(self.root, self.config, "fictionalqa", "t")
        self.assertEqual(manifest["quantization"], "Q4_K_M")  # same accuracy everywhere, so the smallest wins
        self.assertEqual((manifest["parameters"], manifest["architecture"], manifest["compliant"]), (17, "llama", True))
        self.assertTrue((self.root / "results/deploy/fictionalqa.json").is_file())
        self.assertEqual(compress.check(self.root, self.config, "fictionalqa"), (True, []))
        deployed = self.root / "models/deploy/fictionalqa/model.gguf"
        deployed.write_bytes(deployed.read_bytes() + b"x")
        ok, problems = compress.check(self.root, self.config, "fictionalqa")
        self.assertFalse(ok)
        self.assertIn("differs", problems[0])

    def test_report_reuses_results(self):
        self.quantized(("Q4_K_M",))
        compress.report(self.root, self.config, "fictionalqa", "t", SERVER, limit=4)
        stamp = (self.root / "results/t-q4_k_m/fictionalqa.json").stat().st_mtime_ns
        compress.report(self.root, self.config, "fictionalqa", "t", SERVER, limit=4)
        self.assertEqual((self.root / "results/t-q4_k_m/fictionalqa.json").stat().st_mtime_ns, stamp)

    def test_nothing_packaged_when_limits_fail(self):
        self.quantized(("Q4_K_M",))
        tight = dataclasses.replace(self.config, limits={**self.config.limits, "max_disk_bytes": 100})
        compress.report(self.root, tight, "fictionalqa", "t", SERVER, limit=4)
        with self.assertRaisesRegex(ValueError, "no level meets all limits"):
            compress.select(self.root, tight, "fictionalqa", "t")
        self.assertFalse((self.root / "models/deploy").exists())
        self.assertEqual(compress.check(self.root, tight, "fictionalqa")[0], False)

    def test_missing_files_and_bad_config(self):
        with self.assertRaisesRegex(ValueError, "run quantize first"):
            compress.report(self.root, self.config, "fictionalqa", "none", SERVER, limit=2)
        (self.root / "configs/compression.json").write_text('{"llama_cpp_dir": "x", "levels": ["Q9_9"]}')
        with self.assertRaisesRegex(ValueError, "unknown quantization"):
            compress.load_settings(self.root)


if __name__ == "__main__":
    unittest.main()
