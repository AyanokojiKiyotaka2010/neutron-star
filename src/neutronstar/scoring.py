"""Rule-based answer scoring. Deterministic; uncertain cases are flagged for human review.
This is NOT semantic evaluation: check the flagged answers by hand."""
import re
from collections import Counter

MONTHS = ["january", "february", "march", "april", "may", "june", "july",
          "august", "september", "october", "november", "december"]
WORDS = {w: i for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve".split())}
SCALES = {"thousand": 1e3, "million": 1e6, "billion": 1e9}
ABSTAIN = re.compile(r"^\W*(unknown|unanswerable|i do not know|i don'?t know|not (available|known|stated|mentioned))\b", re.I)
NEGATION = {"not", "no", "never", "neither", "nor"}


def tokens(text):
    words = re.findall(r"\d+(?:[.,]\d+)*|[^\W\d_]+", text.casefold())
    return [w for w in words if w not in {"a", "an", "the"}]


def dates(text):
    """Set of (year, month, day); missing parts are None."""
    t, found = text.casefold(), set()
    month = "(" + "|".join(MONTHS) + ")"
    patterns = [
        (r"\b(\d{4})-(\d\d)-(\d\d)\b", lambda g: (int(g[0]), int(g[1]), int(g[2]))),
        (rf"\b{month} (\d{{1,2}})(?:st|nd|rd|th)?,? (\d{{4}})\b", lambda g: (int(g[2]), MONTHS.index(g[0]) + 1, int(g[1]))),
        (rf"\b(\d{{1,2}})(?:st|nd|rd|th)? (?:of )?{month},? (\d{{4}})\b", lambda g: (int(g[2]), MONTHS.index(g[1]) + 1, int(g[0]))),
        (rf"\b{month},? (\d{{4}})\b", lambda g: (int(g[1]), MONTHS.index(g[0]) + 1, None)),
        (rf"\b{month} (\d{{1,2}})(?:st|nd|rd|th)?\b", lambda g: (None, MONTHS.index(g[0]) + 1, int(g[1]))),
        (r"\b((?:19|20|21)\d\d)\b", lambda g: (int(g[0]), None, None)),
    ]
    for pattern, make in patterns:
        for match in re.finditer(pattern, t):
            found.add(make(match.groups()))
        t = re.sub(pattern, " ", t)
    return found


def numbers(text):
    found, parts = set(), tokens(text)
    for i, word in enumerate(parts):
        if word[0].isdigit():
            try:
                value = float(word.replace(",", ""))
            except ValueError:
                continue
        elif word in WORDS:
            value = float(WORDS[word])
        else:
            continue
        if i + 1 < len(parts) and parts[i + 1] in SCALES:
            value *= SCALES[parts[i + 1]]
        found.add(value)
    return found


def _units(text):
    return {w.rstrip("s") for w in tokens(text) if not w[0].isdigit() and w not in WORDS and w not in SCALES}


def judge(reference, prediction, category):
    """Return (correct, needs_review)."""
    abstained = bool(ABSTAIN.match(prediction.strip()))
    if reference == "UNKNOWN":
        return abstained, False
    if abstained or not prediction.strip():
        return False, False
    ref, pred = tokens(reference), tokens(prediction)
    if ref == pred:
        return True, False
    if category == "date" and dates(reference):
        r, p = dates(reference), dates(prediction)
        ok = len(r) == len(p) and all(
            any(all(a is None or a == b for a, b in zip(x, y)) for y in p) for x in r)
        return ok, False
    if category == "numeric" and numbers(reference):
        if numbers(reference) != numbers(prediction):
            return False, False
        ru, pu = _units(reference), _units(prediction)
        if ru and pu and not ru & pu:
            return False, True
        return True, False
    contained = any(pred[i:i + len(ref)] == ref for i in range(len(pred) - len(ref) + 1)) if ref else False
    if contained and len(pred) <= 3 * len(ref) + 5 and not (NEGATION & set(pred)) - set(ref):
        return True, len(pred) > len(ref) + 5
    overlap = sum((Counter(ref) & Counter(pred)).values())
    f1 = 2 * overlap / (len(ref) + len(pred)) if overlap else 0.0
    ok = f1 >= 0.8 and not (NEGATION & (set(pred) ^ set(ref)))
    return ok, f1 >= 0.4 or category in ("false_premise", "multi_fact")


def error_type(reference, prediction, category):
    abstained = bool(ABSTAIN.match(prediction.strip()))
    if reference == "UNKNOWN":
        return "answered_unknown_question"
    if abstained:
        return "incorrect_unknown"
    return {"date": "date_mistake", "numeric": "numeric_mistake",
            "false_premise": "false_premise_accepted"}.get(category, "wrong_or_missing_fact")


def score(items, predictions, reviews=None):
    """items: dev questions; predictions: {id: text}; reviews: {id: bool} human overrides."""
    reviews, rows = reviews or {}, []
    for q in items:
        qid = q["question_id"]
        answer = predictions.get(qid, "")
        correct, review = judge(q["answer"], answer, q["category"])
        if qid in reviews:
            correct, review = reviews[qid], False
        rows.append({"question_id": qid, "category": q["category"], "question": q["question"],
                     "expected": q["answer"], "prediction": answer, "correct": correct,
                     "needs_review": review,
                     "error": None if correct else error_type(q["answer"], answer, q["category"])})
    by_category = {}
    for name in sorted({r["category"] for r in rows}):
        group = [r for r in rows if r["category"] == name]
        right = sum(r["correct"] for r in group)
        by_category[name] = {"n": len(group), "correct": right, "accuracy": round(right / len(group), 4)}
    summary = {"n": len(rows), "correct": sum(r["correct"] for r in rows),
               "accuracy": round(sum(r["correct"] for r in rows) / len(rows), 4) if rows else 0.0,
               "needs_review": sum(r["needs_review"] for r in rows),
               "by_category": by_category,
               "errors": dict(Counter(r["error"] for r in rows if r["error"]))}
    return rows, summary
