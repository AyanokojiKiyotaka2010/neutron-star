import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

from neutronstar import distill, examples as ex, train

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = all(importlib.util.find_spec(m) for m in ("torch", "transformers"))


class ByteTokenizer:
    eos_token_id = 256

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": list(text.encode())}


class PlanTests(unittest.TestCase):
    def test_configs_valid(self):
        for name in ("fictionalqa", "repliqa", "genesis"):
            self.assertFalse(distill.load_settings(ROOT, name)["kd"]["enabled"])

    def test_bad_settings_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "configs" / "distill"
            folder.mkdir(parents=True)
            good = json.loads((ROOT / "configs/distill/genesis.json").read_text())
            for change in ({"teacher_repeat": 0}, {"use_teacher_questions": "yes"}, {"kd": {**good["kd"], "temperature": 0}},
                           {"kd": {**good["kd"], "weight": -1}}, {"kd": {**good["kd"], "top_k": 0}}):
                (folder / "x.json").write_text(json.dumps({**good, **change}))
                with self.assertRaises(ValueError, msg=str(change)):
                    distill.load_settings(Path(tmp), "x")

    def test_examples_mix_and_kd_attachment(self):
        tok = ByteTokenizer()
        answer = list(b" x") + [256]
        records = {"documents": [{"doc_id": "d", "text": "abc"}]}
        questions = [{"question_id": "h1", "question": "q", "answer": "x"},
                     {"question_id": "t-1", "question": "q2", "answer": "x"},
                     {"question_id": "h2", "question": "q3", "answer": "x"}]
        kd = {"h1": {"answer_ids": answer, "topk_ids": [[1, 2]] * 3, "topk_logprobs": [[-1.0, -2.0]] * 3},
              "h2": {"answer_ids": [9, 9, 9], "topk_ids": [[1, 2]] * 3, "topk_logprobs": [[-1.0, -2.0]] * 3}}
        settings = {"max_length": 64, "qa_repeat": 3}
        out, counts = distill.build_distill(tok, "{question}:", records, questions, settings,
                                            teacher_ids={"t-1"}, teacher_repeat=2, kd=kd)
        self.assertEqual((counts["human_qa"], counts["teacher_qa"], counts["kd_examples"], counts["kd_token_mismatch"]),
                         (2, 1, 1, 1))
        self.assertEqual(len(out), 1 + 2 * 3 + 1 * 2)
        self.assertEqual(sum(len(e) == 3 for e in out), 3)  # the kd example, repeated 3 times

    def test_missing_inputs_are_clear_errors(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, "Phase 4"):
                distill.load_accepted(Path(tmp))
            with self.assertRaisesRegex(ValueError, "--stage kd"):
                distill.load_kd(Path(tmp), "v")


@unittest.skipUnless(HAS_TORCH, "torch and transformers not installed")
class TorchTests(unittest.TestCase):
    """Real maths on a tiny randomly initialised model. No downloads."""

    def model(self):
        import torch
        from transformers import LlamaConfig, LlamaForCausalLM
        torch.manual_seed(0)
        return LlamaForCausalLM(LlamaConfig(vocab_size=300, hidden_size=32, intermediate_size=64,
                                            num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)).eval()

    def example(self):
        return ex.qa_example(ByteTokenizer(), "{question}:", {"question": "ab", "answer": "c"}, 40)

    def test_kl_matches_python_reference(self):
        import torch
        model, (ids, labels) = self.model(), self.example()
        start, n = 3, 3
        kd = {"ids": [[5, 6, 7]] * n, "logp": [[-1.0, -2.0, -3.0]] * n}
        loss = distill.KDLoss(2.0, 1.0)
        with torch.no_grad():
            logits = model(torch.tensor([ids])).logits[0]
            got = loss.kl(logits, start, kd, "cpu").item()
        terms = []
        for j in range(n):
            z = [logits[start - 1 + j][i].item() / 2.0 for i in (5, 6, 7)]
            norm = math.log(sum(math.exp(v) for v in z))
            p = [math.exp(v / 2.0) for v in (-1.0, -2.0, -3.0)]
            p = [v / sum(p) for v in p]
            terms.append(sum(pi * (math.log(pi) - (zi - norm)) for pi, zi in zip(p, z)))
        self.assertAlmostEqual(got, sum(terms) / n, places=4)

    def test_total_loss_and_stats(self):
        import torch
        model, example = self.model(), self.example()
        kd = {"ids": [[5, 6, 7]] * 3, "logp": [[-1.0, -2.0, -3.0]] * 3}
        loss = distill.KDLoss(2.0, 0.5)
        total = loss(model, [(*example, kd)], "cpu", 256)
        stats = loss.pop_stats()
        self.assertAlmostEqual(total.item(), stats["ce"] + 0.5 * 4.0 * stats["kd"], places=3)
        plain = distill.KDLoss(2.0, 0.5)(model, [example], "cpu", 256)
        self.assertAlmostEqual(plain.item(), stats["ce"], places=4)
        total.backward()
        self.assertTrue(any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters()))

    def test_teacher_topk_and_zero_kl_against_itself(self):
        import torch
        model = self.model()
        prompt, answer = list(b"ab:"), list(b" c") + [256]
        ids, logp = distill.teacher_topk(model, prompt, answer, 3, "cpu")
        self.assertEqual((len(ids), len(ids[0]), len(logp[0])), (3, 3, 3))
        self.assertTrue(all(row == sorted(row, reverse=True) for row in logp))
        with torch.no_grad():
            logits = model(torch.tensor([prompt + answer])).logits[0]
            kl = distill.KDLoss(1.0, 1.0).kl(logits, 3, {"ids": ids, "logp": logp}, "cpu").item()
        self.assertLess(abs(kl), 1e-3)

    def test_training_loop_with_kd_loss(self):
        example = self.example()
        kd = {"ids": [[5, 6, 7]] * 3, "logp": [[-1.0, -2.0, -3.0]] * 3}
        data = [(*example, kd), example, (list(b"plain text"), list(b"plain text"))] * 4
        settings = dict(train.load_settings(ROOT, "genesis"), max_steps=4, batch_size=2, accumulation=1,
                        learning_rate=1e-3, gradient_checkpointing=False, eval_every=2, save_every=2)
        with tempfile.TemporaryDirectory() as tmp:
            _, record = train.fit(self.model(), ByteTokenizer(), data, [example], settings, 1, "cpu",
                                  Path(tmp), {"t": 1}, loss_fn=distill.KDLoss(2.0, 1.0))
            rows = [json.loads(l) for l in (Path(tmp) / "train_log.jsonl").read_text().splitlines()]
        self.assertTrue(record["finished"])
        self.assertIn("kd", rows[-1])


if __name__ == "__main__":
    unittest.main()
