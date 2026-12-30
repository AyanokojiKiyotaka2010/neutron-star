"""Research log: one append-only record per run (results/ledger.jsonl).

Records dataset, run id, tokens, hardware, elapsed time and failed runs, as the Week 2 brief advises.
Nothing here is private: no questions, answers or keys.
"""
import contextlib
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

from .env_check import collect

LEDGER = Path("results") / "ledger.jsonl"


def _now():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _append(root: Path, row):
    path = root / LEDGER
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")


class Run:
    def __init__(self):
        self.extra = {}

    def update(self, **values):
        self.extra.update(values)


@contextlib.contextmanager
def track(root: Path, kind, dataset, label, **details):
    """Record a run as started, then as finished, failed or interrupted (also when it raises)."""
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    try:
        hardware = collect(root)
    except Exception:  # hardware facts are nice to have, never a reason to stop a run
        hardware = None
    base = {"run_id": re.sub(r"[^A-Za-z0-9._-]", "_", f"{kind}-{dataset}-{label}-{stamp}"), "kind": kind,
            "dataset": dataset, "label": label, "hardware": hardware, "started": _now(), **details}
    _append(root, {**base, "status": "started"})
    run, begun, status, error = Run(), time.time(), "finished", None
    try:
        yield run
    except KeyboardInterrupt:
        status = "interrupted"
        raise
    except BaseException as e:
        status, error = "failed", f"{type(e).__name__}: {e}"[:500]
        raise
    finally:
        _append(root, {**base, **run.extra, "status": status, "error": error, "ended": _now(),
                       "elapsed_seconds": round(time.time() - begun, 1)})


def read(root: Path):
    """Latest record of every run."""
    path = root / LEDGER
    latest = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                row = json.loads(line)
                latest[row["run_id"]] = row
    return list(latest.values())


def summary(root: Path):
    rows = read(root)
    teacher = sum((r.get("teacher_tokens") or {}).get("prompt", 0) + (r.get("teacher_tokens") or {}).get("completion", 0)
                  for r in rows)
    return {"runs": len(rows), "finished": sum(r["status"] == "finished" for r in rows),
            "failed": sum(r["status"] in ("failed", "interrupted") for r in rows),
            "still_marked_started": sum(r["status"] == "started" for r in rows),
            "student_tokens": sum(r.get("student_tokens") or 0 for r in rows), "teacher_tokens": teacher,
            "hours": round(sum(r.get("elapsed_seconds") or 0 for r in rows) / 3600, 2)}


def table(root: Path):
    rows = sorted(read(root), key=lambda r: r["started"])
    if not rows:
        return "no runs recorded yet"
    lines = [f"{'started':20} {'kind':10} {'dataset':12} {'label':22} {'status':11} {'minutes':>8}"]
    for r in rows:
        lines.append(f"{r['started'][:19]:20} {r['kind']:10} {r['dataset']:12} {r['label'][:22]:22} "
                     f"{r['status']:11} {(r.get('elapsed_seconds') or 0) / 60:8.1f}")
    s = summary(root)
    lines.append(f"{s['runs']} runs, {s['failed']} failed; student tokens {s['student_tokens']:,}; "
                 f"teacher tokens {s['teacher_tokens']:,}; {s['hours']} hours")
    return "\n".join(lines)
