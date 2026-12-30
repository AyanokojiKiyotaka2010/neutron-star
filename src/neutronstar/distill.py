"""Phase 5: knowledge distillation on top of the Phase 3 training loop.

Response-based: the student also learns from the teacher-written questions of Phase 4.
Logit-based (optional): context distillation. A local teacher that SHARES the student's tokenizer reads the
source document plus the question; its top-k next-token probabilities on the answer are saved. The student sees
only the question and is trained to match them: L = CE + weight * T^2 * KL(teacher || student) over the top-k.
Feature-based distillation is not implemented (see docs/distillation.md).
"""
import hashlib
import json
from functools import partial
from pathlib import Path

from . import examples as ex
from . import train
from .evaluate import file_sha


def load_settings(root: Path, dataset):
    cfg = json.loads((root / "configs" / "distill" / f"{dataset}.json").read_text(encoding="utf-8"))
    kd = cfg.get("kd", {})
    if type(cfg.get("teacher_repeat")) is not int or cfg["teacher_repeat"] < 1:
        raise ValueError("teacher_repeat must be a positive integer")
    if type(cfg.get("use_teacher_questions")) is not bool or type(kd.get("enabled")) is not bool:
        raise ValueError("use_teacher_questions and kd.enabled must be true or false")
    for name in ("top_k", "max_teacher_tokens"):
        if type(kd.get(name)) is not int or kd[name] < 1:
            raise ValueError(f"kd.{name} must be a positive integer")
    if not isinstance(kd.get("temperature"), (int, float)) or kd["temperature"] <= 0:
        raise ValueError("kd.temperature must be positive")
    if not isinstance(kd.get("weight"), (int, float)) or kd["weight"] < 0:
        raise ValueError("kd.weight must be zero or more")
    return cfg


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def load_accepted(folder: Path):
    path = folder / "supervision" / "accepted.jsonl"
    if not path.is_file():
        raise ValueError(f"{path} not found: finish Phase 4 (supervise --stage build) first")
    return read_jsonl(path), file_sha(path)


def kd_folder(root: Path, dataset):
    return root / "runs" / "distill" / dataset / "kd"


def load_kd(folder: Path, version):
    meta_path = folder / "meta.json"
    if not meta_path.is_file():
        raise ValueError(f"no teacher logits in {folder}: run --stage kd first")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta["dataset_version"] != version:
        raise ValueError("teacher logits were made for a different data version; run --stage kd again")
    records = read_jsonl(folder / "topk.jsonl")
    return {r["question_id"]: r for r in records}, meta


def build_distill(tokenizer, template, records, questions, settings, seed=0, *, teacher_ids, teacher_repeat, kd):
    """Documents + human questions + teacher questions. Examples with teacher logits carry a third item."""
    templates = ex.templates_of(template)
    docs = ex.document_set(tokenizer, records["documents"], settings["max_length"],
                           settings.get("pack_documents", False), seed)
    human = [q for q in questions if q["question_id"] not in teacher_ids]
    teacher = [q for q in questions if q["question_id"] in teacher_ids]
    counts = {"qa_skipped_too_long": 0, "kd_examples": 0, "kd_token_mismatch": 0}
    out = []

    def passes(items, repeats):
        for repeat in range(repeats):
            for q in items:
                example = ex.qa_example(tokenizer, ex.template_for(templates, q["question_id"], repeat), q,
                                        settings["max_length"])
                if example is None:
                    counts["qa_skipped_too_long"] += repeat == 0
                    continue
                record = (kd or {}).get(q["question_id"])
                if record:
                    answer = example[0][len(example[0]) - len(record["answer_ids"]):]
                    if answer == record["answer_ids"]:
                        example = (*example, {"ids": record["topk_ids"], "logp": record["topk_logprobs"]})
                        counts["kd_examples"] += repeat == 0
                    else:
                        counts["kd_token_mismatch"] += repeat == 0
                out.append(example)

    passes(human, settings["qa_repeat"])
    passes(teacher, teacher_repeat)
    counts.update(document_chunks=len(docs), human_qa=len(human), teacher_qa=len(teacher),
                  qa_repeat=settings["qa_repeat"], teacher_repeat=teacher_repeat, prompt_formats=len(templates))
    return docs + out, counts


class KDLoss:
    """CE on all labelled tokens (as in the baseline) + weight * T^2 * top-k KL on answer tokens."""

    def __init__(self, temperature, weight):
        self.temperature, self.weight = float(temperature), float(weight)
        self.sums = {"ce": 0.0, "kd": 0.0, "n": 0, "n_kd": 0}

    def __call__(self, model, batch, device, pad_id):
        import torch
        padded = ex.pad([(e[0], e[1]) for e in batch], pad_id)
        out = model(**{k: torch.tensor(v, device=device) for k, v in padded.items()})
        terms = []
        for row, example in enumerate(batch):
            kd = example[2] if len(example) > 2 else None
            if kd:
                start = sum(1 for label in example[1] if label == ex.IGNORE)
                terms.append(self.kl(out.logits[row], start, kd, device))
        self.sums["ce"] += out.loss.item()
        self.sums["n"] += 1
        if not terms:
            return out.loss
        kd_loss = torch.stack(terms).mean()
        self.sums["kd"] += kd_loss.item()
        self.sums["n_kd"] += 1
        return out.loss + self.weight * self.temperature ** 2 * kd_loss

    def kl(self, logits, start, kd, device):
        import torch
        n = len(kd["ids"])
        student = logits[start - 1:start - 1 + n].float() / self.temperature
        ids = torch.tensor(kd["ids"], device=device)
        gathered = student.gather(1, ids)
        log_q = gathered - torch.logsumexp(gathered, dim=1, keepdim=True)
        p = torch.softmax(torch.tensor(kd["logp"], device=device) / self.temperature, dim=1)
        return (p * (torch.log(p.clamp_min(1e-12)) - log_q)).sum(dim=1).mean()

    def pop_stats(self):
        s, self.sums = self.sums, {"ce": 0.0, "kd": 0.0, "n": 0, "n_kd": 0}
        return {"ce": round(s["ce"] / max(1, s["n"]), 4), "kd": round(s["kd"] / max(1, s["n_kd"]), 4)}


def teacher_topk(model, prompt_ids, answer_ids, k, device):
    """Teacher's top-k log-probabilities at each answer position, teacher-forced on the gold answer."""
    import torch
    ids = torch.tensor([prompt_ids + answer_ids], device=device)
    with torch.no_grad():
        logits = model(ids).logits[0, len(prompt_ids) - 1:len(prompt_ids) - 1 + len(answer_ids)].float()
    top = torch.log_softmax(logits, dim=-1).topk(k, dim=-1)
    return top.indices.tolist(), [[round(x, 4) for x in row] for row in top.values.tolist()]


def precompute_kd(root: Path, config, dataset, base=None, limit=None):
    """Stage 'kd': the only stage that needs the logit teacher. Resumable."""
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
    except ImportError:
        raise ValueError("needs: pip install -r requirements/ml.txt") from None
    dcfg, student = load_settings(root, dataset), config.students[dataset]
    kd = dcfg["kd"]
    if not kd["enabled"] or not kd["teacher_path"]:
        raise ValueError(f"set kd.enabled and kd.teacher_path in configs/distill/{dataset}.json")
    records, version = train.load_data(root / student["processed_dir"])
    tokenizer = AutoTokenizer.from_pretrained(base or student["base_model"])
    teacher_tokenizer = AutoTokenizer.from_pretrained(kd["teacher_path"])
    if tokenizer.get_vocab() != teacher_tokenizer.get_vocab():
        raise ValueError("teacher and student use different tokenizers: logit distillation is not possible; "
                         "use response-based distillation or a teacher from the same model family")
    template = json.loads((root / "configs" / "eval.json").read_text(encoding="utf-8"))["prompt"]
    questions = list(records["train"])
    if dcfg["use_teacher_questions"]:
        questions += load_accepted(root / student["processed_dir"])[0]
    docs = {d["doc_id"]: d["text"] for d in records["documents"]}
    questions = sorted((q for q in questions if q["doc_id"] in docs),
                       key=lambda q: hashlib.sha256(f"{config.seed}:{q['question_id']}".encode()).hexdigest())
    folder = kd_folder(root, dataset)
    folder.mkdir(parents=True, exist_ok=True)
    meta = {"teacher_path": str(kd["teacher_path"]), "top_k": kd["top_k"], "dataset_version": version,
            "prompt_sha": hashlib.sha256(template.encode()).hexdigest(), "student_base": str(base or student["base_model"])}
    meta_path, out_path = folder / "meta.json", folder / "topk.jsonl"
    if meta_path.is_file() and json.loads(meta_path.read_text(encoding="utf-8")) != meta:
        raise ValueError(f"{folder} was made with different settings; delete it or change them back")
    meta_path.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    done = {r["question_id"] for r in read_jsonl(out_path)} if out_path.is_file() else set()
    todo = [q for q in questions if q["question_id"] not in done][:limit or None]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        kd["teacher_path"], torch_dtype=torch.float16 if device == "cuda" else torch.float32).to(device).eval()
    skipped = 0
    with out_path.open("a", encoding="utf-8", newline="\n") as f:
        for n, q in enumerate(todo, 1):
            prompt = ex.encode(tokenizer, docs[q["doc_id"]] + "\n\n" + template.replace("{question}", q["question"]))
            answer = ex.encode(tokenizer, " " + q["answer"]) + [tokenizer.eos_token_id]
            if len(prompt) + len(answer) > kd["max_teacher_tokens"]:
                skipped += 1
                continue
            ids, logp = teacher_topk(model, prompt, answer, kd["top_k"], device)
            f.write(json.dumps({"question_id": q["question_id"], "answer_ids": answer,
                                "topk_ids": ids, "topk_logprobs": logp}) + "\n")
            f.flush()
            if n % 200 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    return {"written": len(todo) - skipped, "skipped_too_long": skipped, "already_done": len(done)}


def run(root: Path, config, dataset, label, method=None, base=None, resume=False, stop_after=None, use_kd=True):
    dcfg = load_settings(root, dataset)
    student = config.students[dataset]
    folder = root / student["processed_dir"]
    extra, accepted_sha, teacher_ids = [], None, set()
    if dcfg["use_teacher_questions"]:
        extra, accepted_sha = load_accepted(folder)
        teacher_ids = {q["question_id"] for q in extra}
    kd_records, kd_meta, loss_fn = None, None, None
    if dcfg["kd"]["enabled"] and use_kd:
        version = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))["version"]
        kd_records, kd_meta = load_kd(kd_folder(root, dataset), version)
        loss_fn = KDLoss(dcfg["kd"]["temperature"], dcfg["kd"]["weight"])
    identity = {"distillation": {"settings": dcfg, "use_kd": loss_fn is not None, "accepted_sha256": accepted_sha,
                                 "kd_meta": kd_meta, "kd_records": len(kd_records or {})}}
    builder = partial(build_distill, teacher_ids=teacher_ids, teacher_repeat=dcfg["teacher_repeat"], kd=kd_records)
    return train.run(root, config, dataset, label, method, base, resume, stop_after, False,
                     extra_questions=extra, builder=builder, loss_fn=loss_fn, extra_identity=identity)
