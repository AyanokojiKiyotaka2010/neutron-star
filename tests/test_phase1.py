"""Uses tiny made-up fixtures; these are not dataset samples."""
import contextlib
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from neutronstar import data
from neutronstar.__main__ import main

ROOT = Path(__file__).resolve().parents[1]
RAW = "data/raw/fictionalqa"


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copytree(ROOT / "configs", self.root / "configs")
        self.raw = self.root / RAW
        self.raw.mkdir(parents=True)
        self.docs = [{"fiction_id": f"d{i}", "fiction": f"Test  town {i} opened in {2000 + i}.\r\n",
                      "event_id": f"e{i}", "style": "news"} for i in range(30)]
        self.qa = [{"question_id": f"q{i}", "fiction_id": f"d{i}", "question": f"When did town {i} open?",
                    "natural_answer": str(2000 + i), "duplicate_root": f"q{i}"} for i in range(30)]
        self.save()

    def save(self):
        for name, rows in (("fictions", self.docs), ("fict_qa", self.qa)):
            (self.raw / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    def build(self):
        return data.build(self.root, "fictionalqa", RAW, 42)

    def rows(self, files, name):
        return [json.loads(line) for line in files[name].decode().splitlines()]

    def test_deterministic_and_split(self):
        first = self.build()
        self.assertEqual(first, self.build())
        train, dev = self.rows(first, "train.jsonl"), self.rows(first, "dev.jsonl")
        self.assertEqual((len(train), len(dev)), (27, 3))
        self.assertEqual(data.leakage(train, dev), 0)
        self.assertEqual(train[0]["category"], "date")

    def test_row_order_does_not_change_split(self):
        first = self.build()["dev.jsonl"]
        self.qa.reverse()
        self.save()
        self.assertEqual(first, self.build()["dev.jsonl"])

    def test_bad_and_duplicate_records_counted(self):
        self.docs.append(dict(self.docs[0], fiction_id="copy"))
        self.qa += [dict(self.qa[0], question_id="same", fiction_id="copy"),
                    dict(self.qa[1], question_id="orphan", fiction_id="nope"),
                    dict(self.qa[2], question_id="empty", natural_answer="")]
        self.save()
        issues = json.loads(self.build()["report.json"])["issues"]
        for name in ("duplicate_documents_merged", "duplicate_qa_removed",
                     "questions_without_document", "malformed_questions"):
            self.assertEqual(issues[name], 1, name)

    def test_shared_wording_or_fact_stays_together(self):
        for q in self.qa[:10]:
            q["question"] = "Same wording?"
        for q in self.qa[8:20]:
            q["duplicate_root"] = "shared"
        self.save()
        for seed in range(30):
            files = data.build(self.root, "fictionalqa", RAW, seed)
            sides = [{q["question_id"] for q in self.rows(files, n)} for n in ("train.jsonl", "dev.jsonl")]
            linked = {f"q{i}" for i in range(20)}
            self.assertTrue(any(linked <= s for s in sides))

    def test_leaking_handwritten_question_rejected(self):
        files = self.build()
        q = self.rows(files, "train.jsonl")[0]
        row = {"question_id": "x", "doc_id": "", "question": q["question"], "answer": "UNKNOWN", "category": "unknown"}
        (self.raw / "dev_extra.jsonl").write_text(json.dumps(row))
        with self.assertRaisesRegex(data.DataError, "leakage"):
            self.build()

    def test_wrong_mapping_and_escape_rejected(self):
        cfg_path = self.root / "configs/data/fictionalqa.json"
        cfg = json.loads(cfg_path.read_text())
        for section, change in (("fields", {"text": "nope"}), ("file", "../../eval_hidden/q.jsonl")):
            bad = json.loads(json.dumps(cfg))
            if section == "fields":
                bad["documents"]["fields"].update(change)
            else:
                bad["documents"]["file"] = change
            cfg_path.write_text(json.dumps(bad))
            with self.assertRaises(data.DataError):
                self.build()

    def test_repliqa_shape_and_csv(self):
        raw = self.root / "data/raw/repliqa"
        raw.mkdir(parents=True)
        rows = [{"document_id": f"d{i // 5}", "document_extracted": f"Report {i // 5}.", "document_topic": "t",
                 "question_id": f"q{i}", "question": f"Item {i}?",
                 "answer": "UNANSWERABLE" if i % 5 == 0 else f"thing {i}"} for i in range(20)]
        (raw / "repliqa_0.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        report = json.loads(data.build(self.root, "repliqa", "data/raw/repliqa", 42)["report.json"])
        self.assertEqual(report["documents"], 4)
        everything = {**report["categories_train"]}
        total = everything.get("unknown", 0) + report["categories_dev"].get("unknown", 0)
        self.assertEqual(total, 4)
        (raw / "a.csv").write_text("a,b\n1,\n")
        self.assertEqual(data.inspect(raw / "a.csv")["records"], 1)

    def test_cli_build_verify_and_tamper(self):
        def run(*args):
            out = io.StringIO()
            with mock.patch.object(sys, "argv", ["x", *args]), mock.patch.object(Path, "cwd", return_value=self.root), \
                    contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                return main()

        self.assertEqual(run("build", "fictionalqa"), 0)
        self.assertEqual(run("verify", "fictionalqa"), 0)
        (self.root / "data/processed/fictionalqa/train.jsonl").write_text("changed")
        self.assertEqual(run("verify", "fictionalqa"), 1)
        self.assertEqual(run("build", "genesis"), 1)


if __name__ == "__main__":
    unittest.main()
