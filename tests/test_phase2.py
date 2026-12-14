import json
import shutil
import struct
import sys
import tempfile
import unittest
from pathlib import Path

from neutronstar import data, evaluate
from neutronstar.config import load_config
from neutronstar.engine import EngineError, Server
from neutronstar.gguf import parameter_count
from neutronstar.scoring import judge, score

ROOT = Path(__file__).resolve().parents[1]
FAKE = [sys.executable, str(ROOT / "tests" / "fake_server.py")]

CASES = [  # category, expected, prediction, correct
    ("recall", "Isabelle Chang", "isabelle chang.", True),
    ("recall", "Isabelle Chang", "It was Isabelle Chang", True),
    ("recall", "Isabelle Chang", "Not Isabelle Chang", False),
    ("recall", "Isabelle Chang", "Mara Elio", False),
    ("recall", "Paris", "UNKNOWN", False),
    ("unknown", "UNKNOWN", "I don't know.", True),
    ("unknown", "UNKNOWN", "Paris", False),
    ("date", "March 5, 2047", "5 March 2047", True),
    ("date", "March 5, 2047", "2047", False),
    ("date", "2047", "In March 2047", True),
    ("date", "2047", "2046 or 2047", False),
    ("numeric", "3 million", "3,000,000", True),
    ("numeric", "12", "twelve", True),
    ("numeric", "12", "13", False),
    ("numeric", "12", "12 or 15", False),
    ("numeric", "5 km", "5 miles", False),
    ("numeric", "25%", "25%", True),
]


def gguf_bytes(shapes):
    text = lambda s: struct.pack("<Q", len(s)) + s.encode()
    out = b"GGUF" + struct.pack("<IQQ", 3, len(shapes), 2)
    out += text("general.name") + struct.pack("<I", 8) + text("test")
    out += text("tokens") + struct.pack("<IIQ", 9, 8, 2) + text("a") + text("b")
    for i, shape in enumerate(shapes):
        out += text(f"t{i}") + struct.pack(f"<I{len(shape)}Q", len(shape), *shape) + struct.pack("<IQ", 0, 0)
    return out


class Phase2Tests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = self.root / "tiny.gguf"
        self.model.write_bytes(gguf_bytes([(3, 4), (5,)]))

    def test_hand_checked_answers(self):
        for category, expected, prediction, correct in CASES:
            with self.subTest(expected=expected, prediction=prediction):
                self.assertEqual(judge(expected, prediction, category)[0], correct)

    def test_review_override_and_summary(self):
        items = [{"question_id": "1", "question": "q", "answer": "blue green", "category": "recall"}]
        self.assertEqual(score(items, {"1": "teal"})[1]["accuracy"], 0)
        self.assertEqual(score(items, {"1": "teal"}, {"1": True})[1]["accuracy"], 1)

    def test_gguf_parameter_count(self):
        self.assertEqual(parameter_count(self.model), 17)
        self.model.write_bytes(b"nope")
        with self.assertRaises(ValueError):
            parameter_count(self.model)

    def prepare(self):
        shutil.copytree(ROOT / "configs", self.root / "configs")
        raw = self.root / "data/raw/fictionalqa"
        raw.mkdir(parents=True)
        docs = [{"fiction_id": f"d{i}", "fiction": f"Town {i} opened.", "event_id": "e", "style": "s"} for i in range(20)]
        qa = [{"question_id": f"q{i}", "fiction_id": f"d{i}", "question": f"When did town {i} open?",
               "natural_answer": str(2000 + i), "duplicate_root": f"q{i}"} for i in range(20)]
        for name, rows in (("fictions", docs), ("fict_qa", qa)):
            (raw / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        config = load_config(self.root)
        folder = self.root / "data/processed/fictionalqa"
        data.write(folder, data.build(self.root, "fictionalqa", "data/raw/fictionalqa", config.seed))
        return config, folder

    def test_end_to_end_with_stand_in_server(self):
        config, folder = self.prepare()
        result = evaluate.run(self.root, config, "fictionalqa", self.model, FAKE, "t", limit=2)
        self.assertEqual((result["n"], result["footprint"]["parameters"]), (2, 17))
        self.assertGreater(result["footprint"]["peak_ram_bytes"], 0)
        self.assertTrue((self.root / "results/t/fictionalqa.json").is_file())
        self.assertTrue((self.root / "runs/t/fictionalqa/predictions.jsonl").is_file())
        (folder / "dev.jsonl").write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "changed"):
            evaluate.load_dev(folder, None, 42)

    def test_server_failure_is_reported(self):
        with self.assertRaisesRegex(EngineError, "did not become ready"):
            with Server([sys.executable, "-c", "raise SystemExit('boom')"], self.model, 8, 1):
                pass


if __name__ == "__main__":
    unittest.main()
