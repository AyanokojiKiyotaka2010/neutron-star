"""Strict deterministic scoring that follows the Week 2 brief.

Reward: +1 correct, 0 for UNKNOWN on an answerable question, -0.125 for any other answer, blank or invalid.
Only UNKNOWN abstains. No fuzzy matching, no partial credit. Normalisation: case, extra whitespace, final . ! ?,
typographic apostrophes, accents, equivalent numbers and supported unit conversions.

This is OUR reading of the brief. Run the organizers' own score.py on the exported predictions
(predictions_official.jsonl) as the final word.
"""
import re
import unicodedata
from collections import Counter

from . import scoring

WRONG = -0.125
UNKNOWN = "UNKNOWN"
QUOTES = {"\u2019": "'", "\u2018": "'", "\u02bc": "'", "\u201c": '"', "\u201d": '"'}
NUMBER = re.compile(r"^([+-]?)(\d[\d,]*(?:\.\d+)?|\.\d+)\s*([^\d\s].*)?$")
UNITS = {}
for dimension, entries in {
    "power": {"w": 1, "watt": 1, "kw": 1e3, "kilowatt": 1e3, "mw": 1e6, "megawatt": 1e6},
    "mass": {"g": 1, "gram": 1, "kg": 1e3, "kilogram": 1e3, "mg": 1e-3, "milligram": 1e-3},
    "length": {"m": 1, "metre": 1, "meter": 1, "km": 1e3, "kilometre": 1e3, "kilometer": 1e3,
               "cm": 1e-2, "centimetre": 1e-2, "centimeter": 1e-2, "mm": 1e-3, "millimetre": 1e-3},
    "area": {"ha": 1e4, "hectare": 1e4},
    "time": {"s": 1, "second": 1, "min": 60, "minute": 60, "h": 3600, "hour": 3600, "day": 86400, "week": 604800},
}.items():
    for name, factor in entries.items():
        UNITS[name] = (dimension, factor)


def normalize(text):
    text = unicodedata.normalize("NFC", str(text))
    for old, new in QUOTES.items():
        text = text.replace(old, new)
    text = " ".join(text.split())
    return re.sub(r"[.!?]+$", "", text).strip().casefold()


def fold(text):
    return "".join(c for c in unicodedata.normalize("NFD", text) if not unicodedata.combining(c))


def singular(word):
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "xes", "sses", "zes")):
        return word[:-2]
    if word.endswith("s") and not word.endswith("ss") and len(word) > 3:
        return word[:-1]
    return word


def quantity(text):
    """(value, (dimension, factor) or None) for numbers with an optional unit, else None."""
    match = NUMBER.match(text)
    if not match:
        return None
    sign, digits, unit = match.groups()
    plain = digits.replace(",", "")
    if len(plain) > 1 and plain[0] == "0" and "." not in plain:
        return None  # identifiers such as 0042 must match exactly
    value = float(plain) * (-1 if sign == "-" else 1)
    if not unit:
        return value, None
    unit = unit.strip().casefold().rstrip(".")
    known = UNITS.get(unit) or UNITS.get(singular(unit))
    return value, known or ("count:" + singular(unit), 1.0)


def same_quantity(a, b):
    (va, ua), (vb, ub) = a, b
    if (ua is None) != (ub is None):
        return False  # a unit may be dropped only where an accepted variant says so
    if ua is None:
        return va == vb
    if ua[0] != ub[0]:
        return False
    x, y = va * ua[1], vb * ub[1]
    return abs(x - y) <= 1e-9 * max(1.0, abs(x), abs(y))


def matches(prediction, accepted):
    p = normalize(prediction)
    if not p:
        return False
    forms, pq = {p, fold(p)}, quantity(p)
    for candidate in accepted:
        c = normalize(candidate)
        if forms & {c, fold(c)}:
            return True
        cq = quantity(c)
        if pq and cq and same_quantity(pq, cq):
            return True
    return False


def judge(expected, prediction, accepted=()):
    """(reward, outcome) with outcome in correct, abstained, wrong, blank."""
    text = "" if prediction is None else str(prediction)
    if not normalize(text):
        return WRONG, "blank"
    abstains = normalize(text) == "unknown"
    if normalize(expected) == "unknown":
        return (1.0, "correct") if abstains else (WRONG, "wrong")
    if abstains:
        return 0.0, "abstained"
    return (1.0, "correct") if matches(text, [expected, *accepted]) else (WRONG, "wrong")


def error_kind(item, outcome, lenient):
    if outcome == "blank":
        return "blank"
    if outcome == "abstained":
        return "incorrect_unknown"
    if item["answer"] == UNKNOWN:
        return "answered_unknown_question"
    if lenient:
        return "format_error"  # the right value is there, but with extra words or in another form
    return {"date": "date_mistake", "numeric": "numeric_mistake",
            "false_premise": "false_premise_accepted"}.get(item["category"], "wrong_value")


def score(items, predictions):
    rows = []
    for q in items:
        prediction = predictions.get(q["question_id"], "")
        reward, outcome = judge(q["answer"], prediction, q.get("accepted", ()))
        lenient = outcome == "wrong" and scoring.judge(q["answer"], prediction, q["category"])[0]
        rows.append({"question_id": q["question_id"], "category": q["category"], "question": q["question"],
                     "expected": q["answer"], "prediction": prediction, "reward": reward, "outcome": outcome,
                     "correct": outcome == "correct", "needs_review": False,
                     "error": None if outcome == "correct" else error_kind(q, outcome, lenient)})
    n = len(rows)
    by_category = {}
    for name in sorted({r["category"] for r in rows}):
        group = [r for r in rows if r["category"] == name]
        right = sum(r["correct"] for r in group)
        by_category[name] = {"n": len(group), "correct": right, "accuracy": round(right / len(group), 4),
                             "mean_reward": round(sum(r["reward"] for r in group) / len(group), 4)}
    right = sum(r["correct"] for r in rows)
    summary = {"n": n, "correct": right, "accuracy": round(right / n, 4) if n else 0.0,
               "mean_reward": round(sum(r["reward"] for r in rows) / n, 4) if n else 0.0,
               "outcomes": dict(Counter(r["outcome"] for r in rows)),
               "by_category": by_category,
               "errors": dict(Counter(r["error"] for r in rows if r["error"])),
               "scorer": "strict (our reading of the Week 2 brief)"}
    return rows, summary
