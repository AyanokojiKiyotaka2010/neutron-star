"""Phase 4: teacher supervision in three separate stages.

generate: call the teacher (always with the source text) and log every raw reply.
build:    offline. Check, filter and write the accepted training questions. No teacher needed.
audit:    draw a fixed sample for a human to check.
Only the training split is used; the teacher never sees development questions.
"""
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import ledger
from .corpus import CorpusIndex
from .data import CATEGORIES, UNKNOWN, key, load_blocklist, normalize
from .data import QuestionIndex as DevIndex
from .scoring import ABSTAIN, dates, numbers
from .train import load_data

BANNED = re.compile(r"\b(the|this|that) (text|document|passage|article|report|story|excerpt)\b|according to the", re.I)
HOSTING = ("local", "colab", "kaggle", "organizer_provided")
SOFT = "ungrounded_number"  # may still be accepted if the verifier supports it
SETTING_KEYS = ("context", "max_context_words", "plan", "verify", "workers", "abort_after", "audit_sample")
AUDIT_GATE = (30, 0.9)  # working assumption: at least 30 audited and 90% judged ok


class TeacherError(RuntimeError):
    pass


def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def load_settings(root: Path, dataset):
    path = root / "configs" / "supervision" / f"{dataset}.json"
    cfg = json.loads(path.read_text(encoding="utf-8"))
    missing = [k for k in SETTING_KEYS if k not in cfg]
    if missing:
        raise ValueError(f"{path.name} is missing {missing}")
    plan = cfg["plan"]
    if cfg["context"] not in ("document", "group"):
        raise ValueError("context must be document or group")
    if not isinstance(plan, dict) or not set(plan) <= set(CATEGORIES) or sum(plan.values()) < 1 \
            or any(type(v) is not int or v < 0 for v in plan.values()):
        raise ValueError(f"plan must map categories {CATEGORIES} to counts")
    for k in ("max_context_words", "workers", "abort_after", "audit_sample"):
        if type(cfg[k]) is not int or cfg[k] < 1:
            raise ValueError(f"{k} must be a positive integer")
    if type(cfg["verify"]) is not bool:
        raise ValueError("verify must be true or false")
    return cfg


def load_teacher(root: Path):
    cfg = json.loads((root / "configs" / "teacher.json").read_text(encoding="utf-8"))
    if not cfg.get("base_url") or not cfg.get("model"):
        raise TeacherError("teacher not configured: set base_url and model in configs/teacher.json")
    declaration = cfg.get("declaration") or {}
    missing = [k for k in ("checkpoint", "hosting", "method") if not declaration.get(k)]
    if missing:
        raise TeacherError(f"declare the teacher in configs/teacher.json (declaration): missing {missing}")
    if declaration["hosting"] not in HOSTING:
        raise TeacherError(f"declaration.hosting must be one of {HOSTING}")
    host = urllib.parse.urlparse(cfg["base_url"]).hostname
    if host not in ("localhost", "127.0.0.1", "::1") and declaration["hosting"] != "organizer_provided":
        raise TeacherError("the teacher must run on this machine or notebook (localhost). "
                           "Private hosted APIs are prohibited by the Week 2 rules")
    return cfg


class Teacher:
    """Any server that speaks the OpenAI chat-completions format (local or the permitted shared one)."""

    def __init__(self, cfg, sleep=time.sleep):
        self.model, self.temperature = cfg["model"], cfg["temperature"]
        self.url = cfg["base_url"].rstrip("/") + "/chat/completions"
        self.max_tokens, self.timeout, self.retries = cfg["max_tokens"], cfg["timeout_seconds"], cfg["retries"]
        self.key = os.environ.get(cfg["api_key_env"]) if cfg.get("api_key_env") else None
        self.sleep = sleep
        local = urllib.parse.urlparse(self.url).hostname in ("localhost", "127.0.0.1", "::1")
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if local \
            else urllib.request.build_opener()

    def ask(self, prompt):
        return self.ask_with_usage(prompt)[0]

    def ask_with_usage(self, prompt):
        """(reply text, token usage reported by the server or {})."""
        body = json.dumps({"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens,
                           "messages": [{"role": "user", "content": prompt}]}).encode()
        headers = {"Content-Type": "application/json"}
        if self.key:
            headers["Authorization"] = f"Bearer {self.key}"
        problem = None
        for attempt in range(self.retries + 1):
            try:
                with self.opener.open(urllib.request.Request(self.url, body, headers), timeout=self.timeout) as r:
                    reply = json.load(r)
                return reply["choices"][0]["message"]["content"] or "", reply.get("usage") or {}
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503, 504):
                    raise TeacherError(f"teacher rejected the request: HTTP {e.code}") from None
                problem = f"HTTP {e.code}"
            except (OSError, KeyError, IndexError, ValueError) as e:
                problem = str(e) or type(e).__name__
            if attempt < self.retries:
                self.sleep(2 ** attempt)
        raise TeacherError(f"teacher unreachable or failing: {problem}")


def extract_json(text, opener):
    """First JSON list ('[') or object ('{') found in a reply, tolerating fences and chatter."""
    text, decoder = re.sub(r"```(?:json)?", "", text), json.JSONDecoder()
    for i, char in enumerate(text):
        if char == opener:
            try:
                return decoder.raw_decode(text[i:])[0]
            except ValueError:
                continue
    return None


def build_contexts(documents, settings, seed, limit=None):
    docs = sorted(documents, key=lambda d: d["doc_id"])
    if settings["context"] == "group":
        groups = {}
        for d in docs:
            groups.setdefault(d.get("group", d["doc_id"]), []).append(d)
        units = []
        for name in sorted(groups):
            current, words = [], 0
            for d in groups[name]:
                n = len(d["text"].split())
                if current and words + n > settings["max_context_words"]:
                    units.append(current)
                    current, words = [], 0
                current.append(d)
                words += n
            units.append(current)
    else:
        units = [[d] for d in docs]
    contexts = []
    for unit in units:
        ids = [d["doc_id"] for d in unit]
        text = "\n\n".join(d["text"] for d in unit)
        contexts.append({"context_id": sha("|".join(ids))[:12], "doc_ids": ids, "text": text, "words": len(text.split())})
    if limit:
        contexts = sorted(contexts, key=lambda c: sha(f"{seed}:{c['context_id']}"))[:limit]
    return contexts


def find_span(text, quote):
    start = text.find(quote)
    if start < 0:
        start = text.lower().find(quote.lower())
    return (start, start + len(quote)) if start >= 0 else None


def precheck(cand, text, settings):
    """(problem, soft). problem is None when the candidate passes every mechanical check."""
    if not isinstance(cand, dict):
        return "malformed_candidate", False
    cat = str(cand.get("category", "")).strip().lower()
    question, answer = normalize(str(cand.get("question") or "")), normalize(str(cand.get("answer") or ""))
    evidence = [normalize(e) for e in str(cand.get("evidence") or "").split("||") if normalize(e)]
    if cat not in CATEGORIES or settings["plan"].get(cat, 0) < 1:
        return "unplanned_category", False
    if not question or not answer:
        return "empty_field", False
    if BANNED.search(question) or len(question.split()) > 60:
        return "not_self_contained", False
    if cat == "unknown":
        return (None, False) if key(answer) == "unknown" else ("bad_answer", False)
    if ABSTAIN.match(answer) or len(answer.split()) > 25:
        return "bad_answer", False
    if not evidence or any(find_span(text, e) is None for e in evidence):
        return "evidence_not_in_text", False
    if cat in ("multi_fact", "long_document", "two_hop") and len(evidence) < 2:
        return "too_little_evidence", False
    if cat == "date":
        found = dates(answer)
        if not found:
            return "not_a_date", False
        if any(y is not None and str(y) not in text for y, _, _ in found):
            return "ungrounded_number", True
    if cat == "numeric":
        found = numbers(answer)
        if not found:
            return "not_a_number", False
        if not found <= numbers(text):
            return SOFT, True
    return None, False


def _verify_prompt(template, text, items):
    lines = [f"{n}. [type: {c['category']}] Q: {c['question']} A: {c['answer']}" for n, (_, c) in enumerate(items, 1)]
    return template.replace("{document}", text).replace("{items}", "\n".join(lines))


def _passages(hits, texts, budget):
    parts, words = [], 0
    for doc_id in hits:
        n = len(texts[doc_id].split())
        if parts and words + n > budget:
            break
        parts.append(f"[{doc_id}] {texts[doc_id]}")
        words += n
    return "\n\n".join(parts)


def generate(root: Path, config, dataset, limit=None, teacher=None):
    """Stage 1. Recorded in the research log with the teacher tokens used."""
    with ledger.track(root, "supervise", dataset, f"teacher-{dataset}") as run:
        result = _generate(root, config, dataset, limit, teacher)
        run.update(teacher_tokens=result["teacher_tokens"], contexts_generated=result["generated_now"])
        return result


def _generate(root, config, dataset, limit, teacher):
    settings, folder = load_settings(root, dataset), root / "runs" / "supervision" / dataset
    records, version = load_data(root / config.students[dataset]["processed_dir"])
    teacher = teacher or Teacher(load_teacher(root))
    gen = (root / "configs/teacher_prompts/generate.txt").read_text(encoding="utf-8")
    ver = (root / "configs/teacher_prompts/verify.txt").read_text(encoding="utf-8")
    plan = "\n".join(f"- {n} {c}" for c, n in settings["plan"].items() if n)
    contexts = [c for c in build_contexts(records["documents"], settings, config.seed, limit)
                if c["words"] <= settings["max_context_words"]]
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / "generations.jsonl"
    done = {cid: r for cid, r in load_records(log).items() if r["status"] == "ok"}
    prompts = {c["context_id"]: gen.replace("{plan}", plan).replace("{document}", c["text"]) for c in contexts}
    fingerprint = {"template_sha": sha(gen), "verify_sha": sha(ver), "verify": settings["verify"], "corpus_check": True}
    index = CorpusIndex(records["documents"]) if settings["verify"] else None
    texts = {d["doc_id"]: d["text"] for d in records["documents"]}
    todo = [c for c in contexts if not (c["context_id"] in done and all(
        done[c["context_id"]].get(k) == v for k, v in fingerprint.items())
        and done[c["context_id"]]["prompt_sha"] == sha(prompts[c["context_id"]]))]
    print(f"{dataset}: {len(contexts)} contexts, {len(todo)} to generate", flush=True)

    def work(ctx):
        record = {"context_id": ctx["context_id"], "prompt_sha": sha(prompts[ctx["context_id"]]), **fingerprint,
                  "teacher": teacher.model, "temperature": teacher.temperature, "status": "ok"}
        started = time.time()
        tokens = record["teacher_tokens"] = {"prompt": 0, "completion": 0}

        def ask(prompt):
            text, usage = teacher.ask_with_usage(prompt)
            tokens["prompt"] += int(usage.get("prompt_tokens") or 0)
            tokens["completion"] += int(usage.get("completion_tokens") or 0)
            return text

        try:
            record["response"] = ask(prompts[ctx["context_id"]])
            candidates = extract_json(record["response"], "[")
            if not isinstance(candidates, list):
                record["status"] = "parse_failed"
            elif settings["verify"]:
                items = [(i, c) for i, c in enumerate(candidates)
                         if precheck(c, ctx["text"], settings)[0] in (None, SOFT)]
                if items:
                    record["verify_response"] = ask(_verify_prompt(ver, ctx["text"], items))
                    verdicts = (extract_json(record["verify_response"], "{") or {}).get("verdicts")
                    if isinstance(verdicts, list) and len(verdicts) == len(items):
                        record["verdicts"] = {str(i): str(v) for (i, _), v in zip(items, verdicts)}
                    else:
                        record["status"] = "verify_failed"
                # UNKNOWN must hold for the WHOLE corpus, not just this text: search it and ask again
                record["corpus_verdicts"], record["corpus_sources"] = {}, {}
                for i, c in items:
                    if record["status"] != "ok":
                        break
                    if str(c.get("category", "")).strip().lower() != "unknown" or \
                            record.get("verdicts", {}).get(str(i)) != "not_in_text":
                        continue
                    hits = [d for d, _ in index.search(str(c.get("question", "")), 5)]
                    reply = ask(_verify_prompt(ver, _passages(hits, texts, 2500), [(i, c)]))
                    verdict = (extract_json(reply, "{") or {}).get("verdicts")
                    if isinstance(verdict, list) and len(verdict) == 1:
                        record["corpus_verdicts"][str(i)], record["corpus_sources"][str(i)] = str(verdict[0]), hits
                    else:
                        record["status"] = "verify_failed"
        except TeacherError as e:
            record.update(status="request_failed", error=str(e))
        record["seconds"] = round(time.time() - started, 1)
        return record

    lock, streak, counts = threading.Lock(), 0, Counter()
    used = {"prompt": 0, "completion": 0}
    with ThreadPoolExecutor(settings["workers"]) as pool:
        futures = [pool.submit(work, c) for c in todo]
        for n, future in enumerate(as_completed(futures), 1):
            record = future.result()
            counts[record["status"]] += 1
            for kind in used:
                used[kind] += record["teacher_tokens"][kind]
            streak = streak + 1 if record["status"] == "request_failed" else 0
            with lock, log.open("a", encoding="utf-8", newline="\n") as f:
                f.write(json.dumps(record, ensure_ascii=False) + "\n")
            if n % 10 == 0:
                print(f"  {n}/{len(todo)} {dict(counts)}", flush=True)
            if streak >= settings["abort_after"]:
                pool.shutdown(wait=True, cancel_futures=True)
                raise TeacherError(f"stopped after {streak} failed requests in a row; "
                                   "progress is saved, fix the teacher and run again")
    return {"contexts": len(contexts), "generated_now": len(todo), "statuses": dict(counts),
            "dataset_version": version, "teacher_tokens": used}


def load_records(path: Path):
    latest = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                record = json.loads(line)
                latest[record["context_id"]] = record
    return latest


def _lines(items):
    return "".join(json.dumps(i, ensure_ascii=False, sort_keys=True) + "\n" for i in items).encode("utf-8")


def sentence_coverage(text, quotes):
    spans = [s for q in quotes if (s := find_span(text, q))]
    sentences, start = [], 0
    for m in re.finditer(r"(?<=[.!?])\s+|\n+", text):
        sentences.append((start, m.start()))
        start = m.end()
    sentences.append((start, len(text)))
    sentences = [s for s in sentences if s[1] > s[0]]
    return sum(any(a < e and s < b for a, b in spans) for s, e in sentences), len(sentences)


def build(root: Path, config, dataset):
    settings = load_settings(root, dataset)
    student = config.students[dataset]
    folder = root / student["processed_dir"]
    records, version = load_data(folder)
    docs = {d["doc_id"]: d["text"] for d in records["documents"]}
    contexts = {c["context_id"]: c for c in build_contexts(records["documents"], settings, config.seed)}
    latest = load_records(root / "runs" / "supervision" / dataset / "generations.jsonl")
    if not latest:
        raise ValueError("no teacher output yet: run --stage generate first")
    train_keys = {key(q["question"]) for q in records["train"]}
    validation_file = folder / "validation.jsonl"
    validation = [json.loads(l) for l in validation_file.read_text(encoding="utf-8").split("\n") if l] \
        if validation_file.is_file() else []
    dev = DevIndex(list(records["dev"]) + validation + load_blocklist(root))  # never teach these wordings
    accepted, rejected, seen = [], [], set()
    context_status, generated, teachers = Counter(), Counter(), set()
    for cid in sorted(latest):
        record, ctx = latest[cid], contexts.get(cid)
        if ctx is None:
            context_status["stale"] += 1
            continue
        context_status[record["status"]] += 1
        if record["status"] != "ok":
            continue
        teachers.add(record["teacher"])
        for i, cand in enumerate(extract_json(record["response"], "[") or []):
            problem, soft = precheck(cand, ctx["text"], settings)
            category = str(cand.get("category", "")).strip().lower() if isinstance(cand, dict) else "?"
            generated[category] += 1
            if settings["verify"] and problem in (None, SOFT):
                verdict = record.get("verdicts", {}).get(str(i))
                wanted = "not_in_text" if category == "unknown" else "supported"
                problem = "not_verified" if verdict is None else None if verdict == wanted else "verifier_rejected"
            elif problem and soft:
                problem = "unverifiable_number"
            if problem is None and settings["verify"] and category == "unknown":
                corpus = record.get("corpus_verdicts", {}).get(str(i))
                problem = "not_verified" if corpus is None else None if corpus == "not_in_text" else "answer_in_corpus"
            if problem is None:
                question = normalize(str(cand["question"]))
                if key(question) in train_keys:
                    problem = "duplicate_of_train"
                elif dev.overlaps(question):
                    problem = "dev_overlap"
                elif key(question) in seen:
                    problem = "duplicate_generated"
            if problem:
                rejected.append({"context_id": cid, "index": i, "reason": problem, "category": category,
                                 "question": str(cand.get("question", "")) if isinstance(cand, dict) else ""})
                continue
            seen.add(key(question))
            answer = UNKNOWN if category == "unknown" else normalize(str(cand["answer"]))
            accepted.append({"question_id": f"t-{cid}-{i}", "doc_id": ctx["doc_ids"][0], "question": question,
                             "answer": answer, "category": category, "fact_id": f"t:{cid}:{i}",
                             "source_ids": ctx["doc_ids"],
                             **({"checked_against": record["corpus_sources"][str(i)]}
                                if category == "unknown" and record.get("corpus_sources", {}).get(str(i)) else {}),
                             "evidence": [normalize(e) for e in str(cand.get("evidence") or "").split("||") if e.strip()]})
    out = folder / "supervision"
    out.mkdir(exist_ok=True)
    (out / "accepted.jsonl").write_bytes(_lines(accepted))
    (out / "rejected.jsonl").write_bytes(_lines(rejected))

    processed = [contexts[c] for c in latest if c in contexts and latest[c]["status"] == "ok"]
    covered = total = docs_hit = 0
    quotes_by_doc = {}
    for a in accepted:
        quotes_by_doc.setdefault(a["doc_id"], []).extend(a["evidence"])
    for ctx in processed:
        for doc_id in ctx["doc_ids"]:
            c, t = sentence_coverage(docs[doc_id], quotes_by_doc.get(doc_id, []))
            covered, total, docs_hit = covered + c, total + t, docs_hit + (c > 0)
    n_docs = sum(len(c["doc_ids"]) for c in processed)
    n_generated = sum(generated.values())
    summary = {
        "dataset": dataset, "dataset_version": version, "teacher_models": sorted(teachers),
        "template_sha": sorted({r.get("template_sha") for r in latest.values()}),
        "settings": settings, "contexts": dict(context_status),
        "teacher_tokens": {k: sum((r.get("teacher_tokens") or {}).get(k, 0) for r in latest.values())
                           for k in ("prompt", "completion")},
        "teacher_declaration": json.loads((root / "configs" / "teacher.json").read_text(encoding="utf-8")).get("declaration"),
        "candidates": n_generated, "accepted": len(accepted),
        "rejection_rate": round(1 - len(accepted) / n_generated, 4) if n_generated else None,
        "rejected_by_reason": dict(Counter(r["reason"] for r in rejected)),
        "generated_by_category": dict(generated),
        "accepted_by_category": dict(Counter(a["category"] for a in accepted)),
        "documents_with_accepted": f"{docs_hit}/{n_docs}",
        "sentence_coverage": round(covered / total, 4) if total else None,
        "audit": audit_result(out / "audit_sample.jsonl", {a["question_id"] for a in accepted})}
    target = root / "results" / "supervision"
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{dataset}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def audit_result(path: Path, accepted_ids):
    if not path.is_file():
        return {"status": "no audit sample yet"}
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]
    rows = [r for r in rows if r["question_id"] in accepted_ids]
    ok, bad = sum(r["verdict"] == "ok" for r in rows), sum(r["verdict"] == "bad" for r in rows)
    if not ok + bad:
        return {"status": "sample written, no verdicts yet", "sample": len(rows)}
    precision = round(ok / (ok + bad), 4)
    return {"status": "passed" if ok + bad >= AUDIT_GATE[0] and precision >= AUDIT_GATE[1] else "not passed",
            "judged": ok + bad, "ok": ok, "bad": bad, "precision": precision,
            "gate": f"at least {AUDIT_GATE[0]} judged and {AUDIT_GATE[1]:.0%} ok (working assumption)"}


def audit(root: Path, config, dataset, force=False):
    settings = load_settings(root, dataset)
    folder = root / config.students[dataset]["processed_dir"] / "supervision"
    path = folder / "audit_sample.jsonl"
    if path.exists() and not force:
        raise ValueError(f"{path} exists and may hold your verdicts; use --force to replace it")
    accepted_file = folder / "accepted.jsonl"
    if not accepted_file.is_file():
        raise ValueError("nothing accepted yet: run --stage build first")
    accepted = [json.loads(line) for line in accepted_file.read_text(encoding="utf-8").split("\n") if line.strip()]
    sample = sorted(accepted, key=lambda a: sha(f"{config.seed}:audit:{a['question_id']}"))[:settings["audit_sample"]]
    rows = [{"question_id": a["question_id"], "doc_id": a["doc_id"], "category": a["category"],
             "question": a["question"], "answer": a["answer"], "evidence": a["evidence"],
             "verdict": None} for a in sample]
    path.write_bytes(_lines(rows))
    return {"written": len(rows), "file": str(path)}
