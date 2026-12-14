import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

from neutronstar import compare, examples as ex, train

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))


class ByteTokenizer:
    eos_token_id = 256

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text.encode())}


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()

    def test_loss_only_on_answer(self):
        ids, labels = ex.qa_example(self.tok, "Q:{question} A:", {"question": "x", "answer": "yz"}, 50)
        self.assertEqual([l for l in labels if l != ex.IGNORE], list(b" yz") + [256])
        self.assertEqual(ids[-4:], labels[-4:])
        self.assertIsNone(ex.qa_example(self.tok, "{question}", {"question": "x" * 60, "answer": "y"}, 50))

    def test_chunks_cover_whole_document(self):
        text = "".join(chr(33 + i % 90) for i in range(1000))
        chunks = [ids for ids, _ in ex.document_examples(self.tok, text, 64)]
        step = 64 - 8
        rebuilt = chunks[0] + [t for c in chunks[1:] for t in c[64 - step:]]
        self.assertEqual(rebuilt, list(text.encode()) + [256])
        self.assertTrue(all(len(c) <= 64 for c in chunks))

    def test_padding(self):
        out = ex.pad([([1, 2], [1, 2]), ([3], [3])], 0)
        self.assertEqual(out["labels"][1], [3, ex.IGNORE])
        self.assertEqual(out["attention_mask"][1], [1, 0])

    def test_order_is_repeatable_and_complete(self):
        first, second = ex.Order(10, 5, 42), ex.Order(10, 5, 42)
        self.assertEqual(first.batch(7), second.batch(7))
        self.assertEqual(sorted(first.batch(0) + first.batch(1)), list(range(10)))

    def test_learning_rate(self):
        rates = [ex.learning_rate(s, 100, 1.0, 0.1) for s in range(100)]
        self.assertEqual(max(rates), rates[9])
        self.assertTrue(0 < rates[99] < 0.05)

    def test_configs(self):
        for name in ("fictionalqa", "repliqa", "genesis"):
            self.assertEqual(train.load_settings(ROOT, name, "lora")["method"], "lora")

    def test_compare_warns_on_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.assertIn("no evaluated", compare.table(root, "genesis"))
            for label, n in (("a", 1), ("b", 2)):
                (root / "results" / label).mkdir(parents=True)
                (root / "results" / label / "genesis.json").write_text(json.dumps({
                    "label": label, "accuracy": 0.5, "n": n, "dataset_version": "v", "tokens_per_second": None,
                    "settings": {"prompt": "p"},
                    "footprint": {"peak_ram_bytes": 1, "disk_bytes": 1, "compliant": False}}))
            self.assertIn("WARNING", compare.table(root, "genesis"))


@unittest.skipUnless(HAS_TORCH, "torch and transformers not installed")
class LoopTests(unittest.TestCase):
    """Real training loop on a tiny randomly initialised model. No downloads."""

    def model(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(0)
        return LlamaForCausalLM(LlamaConfig(vocab_size=300, hidden_size=32, intermediate_size=64,
                                            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2))

    def test_resume_matches_uninterrupted_run(self):
        import torch
        tok = ByteTokenizer()
        data = [(list(f"fact {i} is {i}".encode()), list(f"fact {i} is {i}".encode())) for i in range(12)]
        settings = dict(train.load_settings(ROOT, "genesis"), max_steps=4, batch_size=2, accumulation=2,
                        learning_rate=1e-2, gradient_checkpointing=False, eval_every=2, save_every=2)
        with tempfile.TemporaryDirectory() as tmp:
            run = lambda folder, **kw: train.fit(self.model(), tok, data, data[:2], settings, 1, "cpu",
                                                 Path(tmp) / folder, {"t": 1}, **kw)
            whole, record = run("a")
            run("b", stop_after=2)
            resumed, _ = run("b", resume=True)
            self.assertEqual(record["steps"], 4)
            for (name, x), (_, y) in zip(whole.named_parameters(), resumed.named_parameters()):
                self.assertTrue(torch.allclose(x, y, atol=1e-6), name)
            with self.assertRaises(ValueError):
                run("a")

    def test_overfit_check(self):
        qa = [ex.qa_example(ByteTokenizer(), "{question}:", {"question": q, "answer": a}, 40)
              for q, a in (("a", "1"), ("b", "2"))]
        result = train.overfit_check(self.model(), ByteTokenizer(), qa, "cpu", steps=200, rate=1e-2)
        self.assertTrue(result["passed"], result)


if __name__ == "__main__":
    unittest.main()
