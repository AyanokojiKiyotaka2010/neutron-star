"""Week 2 realignment: strict scoring, Atlas-shaped data, official validation files, leakage guards,
prompt formats, packing, research log, teacher rules, corpus-wide UNKNOWN checks. Uses made-up fixtures."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

from neutronstar import corpus, data, evaluate, examples as ex, ledger, smoketest, strict, supervise, train
from neutronstar.__main__ import COMMANDS, build_parser
from neutronstar.config import load_config
from test_phase4 import SupervisionFixture

ROOT = Path(__file__).resolve().parents[1]
SERVER = [sys.executable, str(ROOT / "tests" / "fake_server.py")]
BYTES = type("T", (), {"eos_token_id": 256, "__call__": lambda self, t, add_special_tokens=False: {"input_ids": list(t.encode())}})()


class StrictTests(unittest.TestCase):
    CASES = [("June", "june.", True), ("jade", "Jade!", True), ("Konstantin Gorbunov", "The answer is Konstantin Gorbunov", False),
             ("California", "California or Texas", False), ("1000 W", "1 kW", True), ("1 kW", "1000 W", True),
             ("12 people", "12", False), ("12", "12 people", False), ("1998", "1998.0", True), ("-5", "5", False),
             ("Bárbara Mello", "Barbara Mello", True), ("O'Brien", "O\u2019Brien", True), ("0042", "42", False),
             ("10 branches", "10 branch", True), ("2 kg", "2000 g", True), ("block printing", "block printing or weaving", False),
             ("UNKNOWN", "unknown.", True)]

    def test_matching(self):
        for expected, prediction, ok in self.CASES:
            with self.subTest(expected=expected, prediction=prediction):
                self.assertEqual(strict.judge(expected, prediction)[0] == 1.0, ok)

    def test_accepted_variants(self):
        self.assertEqual(strict.judge("12 people", "12", accepted=["12"])[0], 1.0)

    def test_reward_table(self):
        self.assertEqual(strict.judge("2003", "2003"), (1.0, "correct"))
        self.assertEqual(strict.judge("2003", "UNKNOWN"), (0.0, "abstained"))
        self.assertEqual(strict.judge("2003", "2004"), (-0.125, "wrong"))
        self.assertEqual(strict.judge("UNKNOWN", "UNKNOWN"), (1.0, "correct"))
        self.assertEqual(strict.judge("UNKNOWN", "taiko"), (-0.125, "wrong"))
        self.assertEqual(strict.judge("UNKNOWN", "I don't know"), (-0.125, "wrong"))
        self.assertEqual(strict.judge("x", "   "), (-0.125, "blank"))
        self.assertEqual(strict.judge("x", None), (-0.125, "blank"))

    def test_summary_and_error_kinds(self):
        items = [{"question_id": str(i), "question": "q", "category": "recall", "answer": a}
                 for i, a in enumerate(["Paris", "Paris", "Paris", "UNKNOWN", "Paris"])]
        preds = {"0": "paris", "1": "It is Paris", "2": "UNKNOWN", "3": "Lyon", "4": "Rome"}
        rows, summary = strict.score(items, preds)
        self.assertEqual([r["error"] for r in rows], [None, "format_error", "incorrect_unknown",
                                                      "answered_unknown_question", "wrong_value"])
        self.assertAlmostEqual(summary["mean_reward"], (1 - 0.125 + 0 - 0.125 - 0.125) / 5, places=4)
        self.assertEqual((summary["correct"], summary["accuracy"]), (1, 0.2))


class Fixture(unittest.TestCase):
    """Temporary project folder with helpers; has no tests of its own."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copytree(ROOT / "configs", self.root / "configs")

    def write(self, rel, rows):
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    def config(self):
        return load_config(self.root)

    def fictional(self):
        raw = "data/raw/fictionalqa"
        self.write(f"{raw}/fictions.jsonl", [{"fiction_id": f"d{i}", "fiction": f"Town {i} opened in {2000 + i}.", "event_id": "e", "style": "s"} for i in range(20)])
        self.write(f"{raw}/fict_qa.jsonl", [{"question_id": f"q{i}", "fiction_id": f"d{i}", "question": f"When did town {i} open?",
                                              "natural_answer": str(2000 + i), "duplicate_root": f"q{i}"} for i in range(20)])
        return raw

    def set_validation(self, rows):
        raw = self.fictional()
        self.write(f"{raw}/val.jsonl", rows)
        path = self.root / "configs/data/fictionalqa.json"
        cfg = json.loads(path.read_text())
        cfg["validation"] = {"file": "val.jsonl", "fields": {"question_id": "id", "question": "q", "answer": "a", "accepted": None}}
        path.write_text(json.dumps(cfg))
        return raw


class DataTests(Fixture):
    def test_atlas_shape_practice_questions_are_dev_only(self):
        self.write("data/raw/atlas/corpus.jsonl", [{"id": f"D{i:03}", "text": f"Fact {i}: Sakazim uses coin {i}."} for i in range(30)])
        self.write("data/raw/atlas/practice.jsonl", [
            {"question_id": "p1", "question": "What coin does Sakazim use?", "expected_answer": "coin 3",
             "accepted_answers": ["Coin 3", "coin three"]},
            {"question_id": "p2", "question": "Who is the mayor?", "expected_answer": "UNKNOWN", "accepted_answers": []},
            {"question_id": "p3", "question": "How long?", "expected_answer": "12 days", "accepted_answers": '["12"]'}])
        files = data.build(self.root, "atlas", "data/raw/atlas", 42)
        train_rows = [json.loads(l) for l in files["train.jsonl"].decode().splitlines()]
        dev = {r["question_id"]: r for r in map(json.loads, files["dev.jsonl"].decode().splitlines())}
        self.assertEqual((train_rows, len(dev)), ([], 3))
        self.assertEqual(dev["p1"]["accepted"], ["Coin 3", "coin three"])
        self.assertEqual(dev["p3"]["accepted"], ["12"])
        self.assertEqual((dev["p2"]["answer"], dev["p2"]["doc_id"]), ("UNKNOWN", ""))
        self.assertEqual(json.loads(files["report.json"])["documents"], 30)
        self.assertNotIn("validation.jsonl", files)

    def test_official_validation_is_kept_apart(self):
        raw = self.set_validation([{"id": "v1", "q": "Who founded Town 4?", "a": "Ann"}, {"id": "v2", "q": "Mayor of Town 4?", "a": "UNKNOWN"}])
        files = data.build(self.root, "fictionalqa", raw, 42)
        validation = [json.loads(l) for l in files["validation.jsonl"].decode().splitlines()]
        self.assertEqual([v["category"] for v in validation], ["unlabeled", "unlabeled"])
        self.assertEqual(json.loads(files["report.json"])["questions_validation"], 2)
        self.assertNotIn("Ann", files["train.jsonl"].decode())

    def test_validation_overlapping_training_is_refused(self):
        raw = self.fictional()
        first = data.build(self.root, "fictionalqa", raw, 42)
        trained = json.loads(first["train.jsonl"].decode().splitlines()[0])["question"]
        self.set_validation([{"id": "v1", "q": trained, "a": "2001"}])
        with self.assertRaisesRegex(data.DataError, "overlap"):
            data.build(self.root, "fictionalqa", raw, 42)

    def test_brief_example_questions_cannot_enter_training(self):
        raw = self.fictional()
        first = data.build(self.root, "fictionalqa", raw, 42)
        target = json.loads(first["train.jsonl"].decode().splitlines()[0])["question_id"]
        rows = [json.loads(l) for l in (self.root / raw / "fict_qa.jsonl").read_text().splitlines()]
        for r in rows:
            if r["question_id"] == target:
                r["question"] = "What currency does Sakazim use?"
        self.write(f"{raw}/fict_qa.jsonl", rows)
        with self.assertRaisesRegex(data.DataError, "brief"):
            data.build(self.root, "fictionalqa", raw, 42)


class ExampleTests(unittest.TestCase):
    def test_single_template_matches_old_behaviour(self):
        docs = [{"doc_id": "d", "text": "abc"}]
        qs = [{"question_id": "1", "question": "q", "answer": "x"}]
        out, counts = ex.build_examples(BYTES, "{question}:", docs, qs, 64, 3)
        self.assertEqual(len(out), 1 + 3)
        self.assertEqual((counts["qa_examples"], counts["prompt_formats"]), (1, 1))

    def test_copies_use_different_prompt_formats(self):
        templates = ["A {question}", "B {question}", "C {question}"]
        q = {"question_id": "7", "question": "q", "answer": "x"}
        out, _ = ex.build_examples(BYTES, templates, [], [q], 64, 3)
        prompts = {bytes(e[0][:-3]) for e in out}  # everything before the 3 answer tokens
        self.assertEqual(len(prompts), 3)
        self.assertTrue(all(e[0][-3:] == list(b" x") + [256] for e in out))

    def test_packing_keeps_documents_whole(self):
        docs = [{"doc_id": f"d{i}", "text": "x" * (5 + i % 7)} for i in range(40)]
        chunks = ex.pack_documents(BYTES, docs, 64, seed=1)
        self.assertTrue(all(len(ids) <= 64 for ids, _ in chunks))
        flat = [t for ids, _ in chunks for t in ids]
        self.assertEqual(flat.count(256), 40)
        self.assertLess(len(chunks), 40)
        self.assertEqual(chunks, ex.pack_documents(BYTES, docs, 64, seed=1))
        for ids, _ in chunks:  # every chunk ends on a document boundary
            self.assertEqual(ids[-1], 256)

    def test_long_documents_are_still_cut(self):
        chunks = ex.pack_documents(BYTES, [{"doc_id": "a", "text": "y" * 200}], 64, seed=0)
        self.assertGreater(len(chunks), 3)


class LedgerTests(unittest.TestCase):
    def test_records_success_failure_and_interrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with ledger.track(root, "train", "atlas", "a") as run:
                run.update(student_tokens=1000)
            with self.assertRaises(RuntimeError):
                with ledger.track(root, "train", "atlas", "b"):
                    raise RuntimeError("boom")
            with self.assertRaises(KeyboardInterrupt):
                with ledger.track(root, "supervise", "atlas", "c") as run:
                    run.update(teacher_tokens={"prompt": 5, "completion": 7})
                    raise KeyboardInterrupt
            by_label = {r["label"]: r for r in ledger.read(root)}
            self.assertEqual([by_label[x]["status"] for x in "abc"], ["finished", "failed", "interrupted"])
            self.assertIn("boom", by_label["b"]["error"])
            summary = ledger.summary(root)
            self.assertEqual((summary["student_tokens"], summary["teacher_tokens"], summary["failed"]), (1000, 12, 2))
            self.assertIn("3 runs", ledger.table(root))


class CorpusTests(unittest.TestCase):
    def test_search_ranks_and_breaks_ties_by_id(self):
        index = corpus.CorpusIndex([{"doc_id": "b", "text": "the mayor of Town 5 is Ana"},
                                    {"doc_id": "a", "text": "Town 5 opened in 2005"},
                                    {"doc_id": "c", "text": "unrelated words entirely"}])
        self.assertEqual([d for d, _ in index.search("who is the mayor of Town 5", 3)][:2], ["b", "a"])
        self.assertEqual(index.search("zzz"), [])


class TeacherRuleTests(SupervisionFixture):
    def write_teacher(self, **changes):
        path = self.root / "configs/teacher.json"
        cfg = json.loads(path.read_text())
        cfg.update(changes)
        path.write_text(json.dumps(cfg))

    def test_remote_hosted_teacher_is_refused(self):
        self.write_teacher(base_url="https://api.example.com/v1")
        with self.assertRaisesRegex(supervise.TeacherError, "Private hosted APIs"):
            self.run_generate()

    def test_undeclared_teacher_is_refused(self):
        self.write_teacher(declaration={"checkpoint": None, "hosting": None, "method": None})
        with self.assertRaisesRegex(supervise.TeacherError, "declare the teacher"):
            self.run_generate()

    def test_answer_found_elsewhere_in_corpus_is_rejected(self):
        raw = self.root / "data/raw/fictionalqa"
        rows = [json.loads(l) for l in (raw / "fictions.jsonl").read_text().splitlines()]
        rows.append({"fiction_id": "d99", "fiction": "The mayor of Town 5 is Ana.", "event_id": "e", "style": "s"})
        (raw / "fictions.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
        from neutronstar import data as d
        d.write(self.root / "data/processed/fictionalqa", d.build(self.root, "fictionalqa", "data/raw/fictionalqa", self.config.seed))
        self.run_generate()
        summary = supervise.build(self.root, self.config, "fictionalqa")
        self.assertGreaterEqual(summary["rejected_by_reason"].get("answer_in_corpus", 0), 1)
        rec = [json.loads(l) for l in (self.root / "runs/supervision/fictionalqa/generations.jsonl").read_text().splitlines()]
        self.assertTrue(any(r.get("corpus_sources") for r in rec))
        self.assertEqual(summary["teacher_declaration"]["hosting"], "local")


class EvaluationTests(Fixture):
    def prepare(self):
        raw = self.set_validation([{"id": "v1", "q": "When did town 1 open please?", "a": "2001"},
                                   {"id": "v2", "q": "Who runs town 2?", "a": "UNKNOWN"}])
        cfg = self.config()
        data.write(self.root / "data/processed/fictionalqa", data.build(self.root, "fictionalqa", raw, cfg.seed))
        model = self.root / "tiny.gguf"
        sys.path.insert(0, str(ROOT / "tests"))
        from gguf_fixture import gguf_bytes
        model.write_bytes(gguf_bytes([(3, 4), (5,)]))
        return cfg, model

    def test_validation_run_and_official_export(self):
        cfg, model = self.prepare()
        result = evaluate.run(self.root, cfg, "fictionalqa", model, SERVER, "t", set_name="validation")
        self.assertEqual((result["set"], result["n"]), ("validation", 2))
        self.assertIn("mean_reward", result)
        self.assertIn("latency", result["footprint"]["within_limits"])
        out = self.root / "runs/t/fictionalqa"
        official = [json.loads(l) for l in (out / "predictions_official.validation.jsonl").read_text().splitlines()]
        self.assertTrue(all(set(r) == {"question_id", "prediction"} for r in official))
        self.assertTrue((self.root / "results/t/fictionalqa.validation.json").is_file())
        self.assertFalse((self.root / "results/t/fictionalqa.json").exists())
        self.assertEqual([r["status"] for r in ledger.read(self.root)], ["finished"])

    def test_prompt_formats_and_errors(self):
        cfg, model = self.prepare()
        result = evaluate.run(self.root, cfg, "fictionalqa", model, SERVER, "p", limit=2, prompt_index=2)
        self.assertTrue(result["prompt_used"].startswith("{question}"))
        with self.assertRaisesRegex(ValueError, "prompt index"):
            evaluate.run(self.root, cfg, "fictionalqa", model, SERVER, "q", prompt_index=9)
        self.assertEqual([r["status"] for r in ledger.read(self.root)].count("failed"), 1)

    def test_missing_validation_is_a_clear_error(self):
        cfg, model = self.prepare()
        (self.root / "configs/data/fictionalqa.json").write_text(json.dumps({**json.loads((ROOT / "configs/data/fictionalqa.json").read_text())}))
        data.write(self.root / "data/processed/fictionalqa", data.build(self.root, "fictionalqa", "data/raw/fictionalqa", cfg.seed))
        with self.assertRaisesRegex(ValueError, "no validation questions"):
            evaluate.run(self.root, cfg, "fictionalqa", model, SERVER, "n", set_name="validation")


class CliTests(unittest.TestCase):
    def test_every_command_is_documented_in_help(self):
        text = build_parser().format_help()
        for name in COMMANDS:
            self.assertIn(name, text)

    def test_smoke_test_data_stage_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = smoketest.synthetic_root(ROOT, Path(tmp))
            self.assertEqual(len(config.students), 3)
            self.assertTrue((Path(tmp) / "data/processed/fictionalqa/dev.jsonl").is_file())


if __name__ == "__main__":
    unittest.main()
