"""Uses a stand-in teacher server (not a language model) and made-up fixtures."""
import json
import re
import shutil
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from neutronstar import data, supervise
from neutronstar.config import load_config

ROOT = Path(__file__).resolve().parents[1]
RAW = "data/raw/fictionalqa"


class FakeTeacher(BaseHTTPRequestHandler):
    calls, mode = {"generate": 0, "verify": 0}, "ok"

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        prompt = body["messages"][0]["content"]
        if FakeTeacher.mode == "fail":
            self.send_response(500)
            self.send_header("Content-Length", "0")
            self.end_headers()
            return
        if "You write training questions" in prompt:
            FakeTeacher.calls["generate"] += 1
            text = prompt.split("TEXT:\n")[1].split("\nEND OF TEXT")[0]
            n = re.search(r"Town (\d+)", text).group(1)
            year = 2000 + int(n)
            items = [
                ("date", f"In which year did Town {n} open?", str(year), f"Town {n} opened in {year}."),
                ("recall", f"Who founded Town {n}?", "Ann", f"Ann founded Town {n}."),
                ("recall", f"When did the town in the document open?", str(year), text),
                ("date", f"When did town {n} open?", str(year), text),
                ("unknown", f"Who was the mayor of Town {n}?", "UNKNOWN", ""),
                ("false_premise", f"Why did Town {n} close in {year}?", f"Actually, Town {n} opened in {year}.", text),
                ("numeric", f"How many towns does the list for Town {n} cover?", "9", text),
                ("recall", f"What is the history of Town {n}?", " ".join(["word"] * 30), text),
                ("date", f"What is the exact date Town {n} opened?", f"{year} FAKEBAD", text),
            ]
            content = "Sure! ```json\n" + json.dumps([
                {"category": c, "question": q, "answer": a, "evidence": e} for c, q, a, e in items]) + "\n```"
        else:
            FakeTeacher.calls["verify"] += 1
            verdicts = []
            for line in prompt.split("ITEMS:\n")[1].split("\n\nReply")[0].split("\n"):
                if "[type: unknown]" in line:
                    town = re.search(r"Town (\d+)\?", line)
                    found = town and f"mayor of Town {town.group(1)} is" in prompt
                    verdicts.append("supported" if found else "not_in_text")
                else:
                    verdicts.append("contradicted" if "FAKEBAD" in line else "supported")
            content = json.dumps({"verdicts": verdicts})
        out = json.dumps({"choices": [{"message": {"content": content}}],
                          "usage": {"prompt_tokens": 10, "completion_tokens": 5}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *args):
        pass


class SupervisionFixture(unittest.TestCase):
    """Set-up shared with other test files; has no tests of its own."""

    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), FakeTeacher)
        threading.Thread(target=cls.server.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()

    def setUp(self):
        FakeTeacher.calls, FakeTeacher.mode = {"generate": 0, "verify": 0}, "ok"
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copytree(ROOT / "configs", self.root / "configs")
        teacher = self.root / "configs/teacher.json"
        cfg = json.loads(teacher.read_text())
        cfg.update(base_url=f"http://127.0.0.1:{self.server.server_port}/v1", model="stand-in", retries=0,
                   declaration={"checkpoint": "stand-in", "revision": "none", "hosting": "local", "method": "test"})
        teacher.write_text(json.dumps(cfg))
        plan = self.root / "configs/supervision/fictionalqa.json"
        settings = json.loads(plan.read_text())
        settings["plan"] = {"recall": 1, "date": 1, "numeric": 1, "false_premise": 1, "unknown": 1, "two_hop": 1}
        plan.write_text(json.dumps(settings))
        raw = self.root / RAW
        raw.mkdir(parents=True)
        docs = [{"fiction_id": f"d{i}", "fiction": f"Town {i} opened in {2000 + i}.", "event_id": "e",
                 "style": "s"} for i in range(20)]
        qa = [{"question_id": f"q{i}", "fiction_id": f"d{i}", "question": f"When did town {i} open?",
               "natural_answer": str(2000 + i), "duplicate_root": f"q{i}"} for i in range(20)]
        for name, rows in (("fictions", docs), ("fict_qa", qa)):
            (raw / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        self.config = load_config(self.root)
        data.write(self.root / "data/processed/fictionalqa",
                   data.build(self.root, "fictionalqa", RAW, self.config.seed))

    def run_generate(self, **kw):
        return supervise.generate(self.root, self.config, "fictionalqa", **kw)


class SupervisionTests(SupervisionFixture):
    def test_full_pipeline(self):
        self.run_generate()
        self.assertEqual(FakeTeacher.calls, {"generate": 20, "verify": 40})  # 20 text checks + 20 corpus checks
        summary = supervise.build(self.root, self.config, "fictionalqa")
        self.assertEqual((summary["candidates"], summary["accepted"]), (180, 80))
        self.assertEqual(summary["teacher_tokens"], {"prompt": 600, "completion": 300})
        reasons = summary["rejected_by_reason"]
        self.assertEqual(reasons["evidence_not_in_text"], 20)
        self.assertEqual(reasons["not_self_contained"], 20)
        self.assertEqual(reasons["bad_answer"], 20)
        self.assertEqual(reasons["verifier_rejected"], 20)
        self.assertEqual(reasons["duplicate_of_train"] + reasons["dev_overlap"], 20)
        self.assertGreater(reasons["dev_overlap"], 0)
        self.assertEqual(summary["accepted_by_category"], {"date": 20, "unknown": 20, "false_premise": 20, "numeric": 20})
        self.assertEqual((summary["documents_with_accepted"], summary["sentence_coverage"]), ("20/20", 1.0))
        accepted = [json.loads(l) for l in (self.root / "data/processed/fictionalqa/supervision/accepted.jsonl")
                    .read_text().splitlines()]
        self.assertTrue(all(a["answer"] == "UNKNOWN" for a in accepted if a["category"] == "unknown"))
        dev = {data.key(json.loads(l)["question"]) for l in
               (self.root / "data/processed/fictionalqa/dev.jsonl").read_text().splitlines()}
        self.assertFalse(dev & {data.key(a["question"]) for a in accepted})

    def test_resume_makes_no_new_calls(self):
        self.run_generate()
        self.run_generate()
        self.assertEqual(FakeTeacher.calls["generate"], 20)

    def test_limit_and_stale_prompt(self):
        self.assertEqual(self.run_generate(limit=5)["generated_now"], 5)
        self.assertEqual(self.run_generate(limit=5)["generated_now"], 0)
        (self.root / "configs/teacher_prompts/generate.txt").write_text(
            (ROOT / "configs/teacher_prompts/generate.txt").read_text() + "\nBe brief.\n")
        self.assertEqual(self.run_generate(limit=5)["generated_now"], 5)

    def test_build_needs_no_teacher(self):
        self.run_generate(limit=3)
        calls = dict(FakeTeacher.calls)
        self.server_url = None
        summary = supervise.build(self.root, self.config, "fictionalqa")
        self.assertEqual(FakeTeacher.calls, calls)
        self.assertEqual(summary["accepted"], 12)

    def test_failures_are_recorded_and_retried(self):
        FakeTeacher.mode = "fail"
        self.assertEqual(self.run_generate(limit=3)["statuses"], {"request_failed": 3})
        self.assertEqual(supervise.build(self.root, self.config, "fictionalqa")["accepted"], 0)
        FakeTeacher.mode = "ok"
        self.assertEqual(self.run_generate(limit=3)["statuses"], {"ok": 3})

    def test_abort_after_repeated_failures(self):
        FakeTeacher.mode = "fail"
        path = self.root / "configs/supervision/fictionalqa.json"
        cfg = json.loads(path.read_text())
        cfg.update(abort_after=2, workers=1)
        path.write_text(json.dumps(cfg))
        with self.assertRaisesRegex(supervise.TeacherError, "stopped after"):
            self.run_generate()

    def test_unconfigured_teacher(self):
        (self.root / "configs/teacher.json").write_text('{"base_url": null, "model": null}')
        with self.assertRaisesRegex(supervise.TeacherError, "not configured"):
            self.run_generate()

    def test_audit_keeps_verdicts_and_reports_precision(self):
        self.run_generate()
        supervise.build(self.root, self.config, "fictionalqa")
        self.assertEqual(supervise.audit(self.root, self.config, "fictionalqa")["written"], 50)
        with self.assertRaises(ValueError):
            supervise.audit(self.root, self.config, "fictionalqa")
        path = self.root / "data/processed/fictionalqa/supervision/audit_sample.jsonl"
        rows = [json.loads(l) for l in path.read_text().splitlines()]
        for i, row in enumerate(rows):
            row["verdict"] = "bad" if i < 3 else "ok"
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        audit = supervise.build(self.root, self.config, "fictionalqa")["audit"]
        self.assertEqual((audit["ok"], audit["bad"], audit["status"]), (47, 3, "passed"))

    def test_helpers(self):
        self.assertEqual(supervise.extract_json('chat ```json\n[{"a": 1}]\n``` bye', "["), [{"a": 1}])
        self.assertIsNone(supervise.extract_json("no json here", "["))
        index = supervise.DevIndex([{"question": "When did Town 7 open?"}])
        self.assertTrue(index.overlaps("when did town 7 open"))
        self.assertFalse(index.overlaps("Who founded Town 7?"))
        settings = supervise.load_settings(ROOT, "fictionalqa")
        good = {"category": "recall", "question": "Who led it?", "answer": "Ann", "evidence": "Ann led it."}
        self.assertEqual(supervise.precheck(good, "Ann led it.", settings), (None, False))
        self.assertEqual(supervise.precheck(good, "Bob led it.", settings)[0], "evidence_not_in_text")
        multi = dict(good, category="two_hop")
        self.assertEqual(supervise.precheck(multi, "Ann led it.", settings)[0], "too_little_evidence")


if __name__ == "__main__":
    unittest.main()
