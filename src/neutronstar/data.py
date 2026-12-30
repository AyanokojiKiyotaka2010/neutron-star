"""Phase 1: load, validate, normalise, split and report one dataset at a time."""
import csv
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

UNKNOWN = "UNKNOWN"
CATEGORIES = ("recall", "paraphrased_recall", "reverse_recall", "multi_fact", "two_hop", "numeric", "date",
              "long_document", "false_premise", "unknown", "unlabeled")
MONTHS = "january|february|march|april|may|june|july|august|september|october|november|december"


class DataError(ValueError):
    pass


def normalize(text):
    text = unicodedata.normalize("NFC", text).replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[^\S\n]+", " ", text)
    return re.sub(r" ?\n(?: ?\n)+ ?", "\n\n", text).strip()


def key(text):
    """Comparison form: ignores case, punctuation and spacing."""
    return " ".join(re.findall(r"\w+", normalize(text).casefold()))


def read_records(path: Path):
    if not path.is_file():
        raise DataError(f"missing file: {path}")
    suffix = path.suffix.lower()
    try:
        if suffix == ".jsonl":
            with path.open(encoding="utf-8-sig") as f:
                rows = [json.loads(line) for line in f if line.strip()]
        elif suffix == ".json":
            rows = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(rows, dict):
                rows = rows.get("data")
        elif suffix == ".csv":
            csv.field_size_limit(10_000_000)
            with path.open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
        elif suffix == ".parquet":
            try:
                import pyarrow.parquet as pq
            except ImportError:
                raise DataError("parquet needs: pip install -r requirements/data.txt") from None
            rows = pq.read_table(path).to_pylist()
        else:
            raise DataError(f"unsupported format: {path.name}")
    except (json.JSONDecodeError, UnicodeDecodeError, csv.Error) as e:
        raise DataError(f"cannot read {path.name}: {e}") from None
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise DataError(f"{path.name} must hold a list of records")
    return rows


def _source(raw: Path, section: dict, label: str, required: tuple):
    fields = section.get("fields", {})
    if not section.get("file") or any(not fields.get(f) for f in required):
        raise DataError(f"{label}: file/field mapping not set in configs/data")
    path = (raw / section["file"]).resolve()
    # Never read outside this dataset's own raw folder (protects hidden evaluation data).
    if raw.resolve() not in path.parents:
        raise DataError(f"{label}: file must be inside {raw}")
    return path, read_records(path), fields


def _value(row, fields, name):
    value = row.get(fields.get(name))
    return "" if value is None else normalize(str(value))


def load_documents(rows, fields, issues):
    docs, alias, by_text = {}, {}, {}
    for row in rows:
        doc_id, text = _value(row, fields, "doc_id"), _value(row, fields, "text")
        if not doc_id or not text:
            issues["malformed_documents"] += 1
            continue
        if doc_id in alias:
            if docs[alias[doc_id]]["text"] != text:
                issues["conflicting_document_ids"] += 1
            continue
        text_key = key(text)
        if text_key in by_text:
            alias[doc_id] = by_text[text_key]
            issues["duplicate_documents_merged"] += 1
            continue
        alias[doc_id] = by_text[text_key] = doc_id
        docs[doc_id] = {"doc_id": doc_id, "text": text}
        for extra in ("group", "style"):
            if _value(row, fields, extra):
                docs[doc_id][extra] = _value(row, fields, extra)
    return docs, alias


def category(answer):
    if answer == UNKNOWN:
        return "unknown"
    a = answer.casefold()
    if re.search(rf"\b({MONTHS})\b.*\d|\d.*\b({MONTHS})\b|^(19|20)\d\d$|\d{{4}}-\d\d-\d\d", a):
        return "date"
    return "numeric" if re.search(r"\d", a) else "recall"


def parse_accepted(value):
    """Accepted answer variants from a list, a JSON list in a string, or a single string."""
    if value is None:
        return []
    if isinstance(value, str):
        text = value.strip()
        if text.startswith("["):
            try:
                value = json.loads(text)
            except ValueError:
                value = [text]
        else:
            value = [text]
    if not isinstance(value, (list, tuple)):
        value = [value]
    seen, out = set(), []
    for item in value:
        item = normalize(str(item))
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def load_questions(rows, fields, alias, unanswerable, issues, needs_document=True):
    seen_ids, seen_pairs, out = set(), set(), []
    skip = {key(v) for v in unanswerable}
    for row in rows:
        qid, doc_id, question, answer = (_value(row, fields, n) for n in ("question_id", "doc_id", "question", "answer"))
        if not (qid and question and answer and (doc_id or not needs_document)):
            issues["malformed_questions"] += 1
        elif needs_document and doc_id not in alias:
            issues["questions_without_document"] += 1
        elif qid in seen_ids:
            issues["duplicate_question_ids"] += 1
        else:
            seen_ids.add(qid)
            answer = UNKNOWN if key(answer) in skip else answer
            pair = (alias.get(doc_id, ""), key(question), key(answer))
            if pair in seen_pairs:
                issues["duplicate_qa_removed"] += 1
                continue
            seen_pairs.add(pair)
            record = {"question_id": qid, "doc_id": alias.get(doc_id, ""), "question": question,
                      "answer": answer, "category": category(answer),
                      "fact_id": _value(row, fields, "fact_id") or qid}
            accepted = [a for a in parse_accepted(row.get(fields.get("accepted"))) if a != answer]
            if accepted and answer != UNKNOWN:
                record["accepted"] = accepted
            out.append(record)
    return out


def load_blocklist(root: Path):
    path = root / "configs" / "blocklist.json"
    if not path.is_file():
        return []
    return [normalize(q) for q in json.loads(path.read_text(encoding="utf-8")).get("questions", [])]


class QuestionIndex:
    """Finds questions that repeat a reference question (same, or 80% word overlap)."""

    def __init__(self, questions):
        texts = [q["question"] if isinstance(q, dict) else q for q in questions]
        self.sets = [set(key(t).split()) for t in texts]
        self.exact = {key(t) for t in texts}
        self.post = {}
        for i, tokens in enumerate(self.sets):
            for t in tokens:
                self.post.setdefault(t, []).append(i)

    def overlaps(self, question, threshold=0.8):
        k = key(question)
        if k in self.exact:
            return True
        tokens = set(k.split())
        hits = Counter(i for t in tokens if len(self.post.get(t, ())) <= 300 for i in self.post.get(t, ()))
        for i, n in hits.items():
            if n >= 0.5 * len(tokens):
                inter = len(tokens & self.sets[i])
                if inter / (len(tokens) + len(self.sets[i]) - inter) >= threshold:
                    return True
        return False


def group_questions(questions):
    """Questions sharing a fact_id or wording form one group (never split across train/dev)."""
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for q in questions:
        parent[find("q:" + key(q["question"]))] = find("f:" + q["fact_id"])
    groups = {}
    for q in questions:
        groups.setdefault(find("f:" + q["fact_id"]), []).append(q)
    return list(groups.values())


def split(questions, seed, fraction):
    def order(group):
        first = min(q["question_id"] for q in group)
        return hashlib.sha256(f"{seed}:{first}".encode()).hexdigest()

    groups = sorted(group_questions(questions), key=order)
    n_dev = max(1, round(len(groups) * fraction)) if len(groups) > 1 else 0
    flat = lambda gs: sorted((q for g in gs for q in g), key=lambda q: q["question_id"])
    return flat(groups[n_dev:]), flat(groups[:n_dev])


def extra_dev(raw, train, dev, docs, issues):
    """Hand-written development questions (false premise, multi-fact, unknown...)."""
    path = raw / "dev_extra.jsonl"
    if not path.is_file():
        return []
    used_ids = {q["question_id"] for q in train + dev}
    used_text = {key(q["question"]) for q in train + dev}
    out = []
    for n, row in enumerate(read_records(path), 1):
        item = {f: normalize(str(row.get(f) or "")) for f in ("question_id", "doc_id", "question", "answer", "category")}
        problem = (
            "unknown category" if item["category"] not in CATEGORIES else
            "missing field" if not all(item[f] for f in ("question_id", "question", "answer")) else
            "duplicate id" if item["question_id"] in used_ids else
            "question already used (leakage)" if key(item["question"]) in used_text else
            "unknown doc_id" if item["doc_id"] and item["doc_id"] not in docs else None)
        if problem:
            raise DataError(f"dev_extra.jsonl record {n}: {problem}")
        used_ids.add(item["question_id"])
        used_text.add(key(item["question"]))
        out.append(item)
    issues["handwritten_dev_questions"] = len(out)
    return out


def leakage(train, dev):
    shared_text = {key(q["question"]) for q in train} & {key(q["question"]) for q in dev}
    shared_fact = {q["fact_id"] for q in train} & {q.get("fact_id") for q in dev}
    return len(shared_text) + len(shared_fact)


def _jsonl(items):
    return "".join(json.dumps(i, ensure_ascii=False, sort_keys=True) + "\n" for i in items).encode("utf-8")


def _sha(data: bytes):
    return hashlib.sha256(data).hexdigest()


def build(root: Path, name: str, raw_dir: str, seed: int):
    """Return {filename: bytes} for one dataset. Writes nothing."""
    cfg_path = root / "configs" / "data" / f"{name}.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    fraction = cfg.get("dev_fraction")
    if not isinstance(fraction, float) or not 0 < fraction < 0.5:
        raise DataError("dev_fraction must be between 0 and 0.5")
    raw, issues = root / raw_dir, Counter()
    doc_path, doc_rows, doc_fields = _source(raw, cfg["documents"], "documents", ("doc_id", "text"))
    needs_document = not cfg["questions"].get("no_document", False)
    q_path, q_rows, q_fields = _source(raw, cfg["questions"], "questions",
                                       ("question_id", "question", "answer") + (("doc_id",) if needs_document else ()))
    for rows, fields in ((doc_rows, doc_fields), (q_rows, q_fields)):
        present = set().union(*(r.keys() for r in rows)) if rows else set()
        absent = sorted({v for v in fields.values() if v} - present)
        if absent:
            raise DataError(f"mapped columns not found: {absent}")
    docs, alias = load_documents(doc_rows, doc_fields, issues)
    questions = load_questions(q_rows, q_fields, alias, cfg.get("unanswerable_values", []), issues, needs_document)
    if not docs or not questions:
        raise DataError("no valid documents or questions")
    if cfg["questions"].get("role") == "dev_only":
        train, dev = [], sorted(questions, key=lambda q: q["question_id"])  # practice questions: evaluation only
    else:
        train, dev = split(questions, seed, fraction)
    dev += extra_dev(raw, train, dev, docs, issues)
    if leakage(train, dev):
        raise DataError("train/dev leakage detected")
    blocked = QuestionIndex(load_blocklist(root))
    if any(blocked.overlaps(q["question"]) for q in train):
        raise DataError("a training question matches an example question printed in the brief")
    validation, validation_path = [], None
    section = cfg.get("validation") or {}
    if section.get("file"):
        validation_path, v_rows, v_fields = _source(raw, section, "validation", ("question_id", "question", "answer"))
        validation = load_questions(v_rows, v_fields, {}, cfg.get("unanswerable_values", []), issues, False)
        for q in validation:
            q["category"] = "unlabeled"
        train_index = QuestionIndex(train)
        if any(train_index.overlaps(q["question"]) for q in validation):
            raise DataError("official validation questions overlap training questions")

    words = {d: len(v["text"].split()) for d, v in docs.items()}
    lengths = sorted(words.values())
    median = lengths[len(lengths) // 2]
    answers = {}
    for q in questions:
        answers.setdefault(key(q["question"]), set()).add(key(q["answer"]))
    report = {
        "dataset": name,
        "documents": len(docs),
        "questions_train": len(train),
        "questions_dev": len(dev),
        "questions_validation": len(validation),
        "fact_groups": len(group_questions(questions)),
        "words_total": sum(lengths),
        "tokens_estimate": round(sum(lengths) * 1.3),
        "words_per_document": {"min": lengths[0], "median": median, "max": lengths[-1]},
        "short_documents": sorted(d for d, n in words.items() if n < median / 4)[:20],
        "long_documents": sorted(d for d, n in words.items() if n > median * 3)[:20],
        "ambiguous_questions": sum(len(a) > 1 for a in answers.values()),
        "categories_train": dict(Counter(q["category"] for q in train)),
        "categories_dev": dict(Counter(q["category"] for q in dev)),
        "issues": dict(issues),
    }
    files = {"documents.jsonl": _jsonl(docs[d] for d in sorted(docs)),
             "train.jsonl": _jsonl(train), "dev.jsonl": _jsonl(dev),
             "report.json": (json.dumps(report, indent=2, sort_keys=True) + "\n").encode()}
    if validation:
        files["validation.jsonl"] = _jsonl(sorted(validation, key=lambda q: q["question_id"]))
    inputs = {p.name: p for p in (doc_path, q_path, raw / "dev_extra.jsonl", validation_path) if p and p.is_file()}
    manifest = {"seed": seed, "config_sha256": _sha(json.dumps(cfg, sort_keys=True).encode()),
                "inputs": {n: _sha(p.read_bytes()) for n, p in inputs.items()},
                "outputs": {n: _sha(b) for n, b in files.items()}}
    manifest["version"] = _sha(json.dumps(manifest, sort_keys=True).encode())[:12]
    files["manifest.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode()
    return files


def write(folder: Path, files: dict):
    folder.mkdir(parents=True, exist_ok=True)
    for name, data in files.items():
        (folder / name).write_bytes(data)


def verify(folder: Path, files: dict):
    """Names of outputs on disk that differ from a fresh rebuild."""
    return [n for n, data in files.items()
            if not (folder / n).is_file() or (folder / n).read_bytes() != data]


def inspect(path: Path):
    rows = read_records(path)
    columns = sorted(set().union(*(r.keys() for r in rows))) if rows else []
    return {"records": len(rows), "columns": {
        c: {"filled": sum(r.get(c) not in (None, "") for r in rows),
            "example": str(next((r[c] for r in rows if r.get(c) not in (None, "")), ""))[:80]}
        for c in columns}}
