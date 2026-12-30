"""Evaluate a GGUF model on one dataset's development questions, closed book."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from . import ledger, strict
from .engine import Server, offline_status
from .gguf import parameter_count


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dev(folder: Path, limit, seed, name="dev"):
    """Read dev.jsonl (or validation.jsonl) only, after checking it matches its manifest."""
    path = folder / f"{name}.jsonl"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if f"{name}.jsonl" not in manifest["outputs"]:
        raise ValueError(f"no {name} questions for this dataset: set them in configs/data and run build")
    if file_sha(path) != manifest["outputs"][f"{name}.jsonl"]:
        raise ValueError(f"{path} changed since it was built; run build again")
    items = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    if limit:
        items = sorted(items, key=lambda q: hashlib.sha256(f"{seed}:{q['question_id']}".encode()).hexdigest())[:limit]
    return items, manifest["version"]


def _version(command):
    try:
        done = subprocess.run([*command, "--version"], capture_output=True, text=True, timeout=30)
        return (done.stdout + done.stderr).strip()[:200]
    except (OSError, subprocess.SubprocessError):
        return None


def footprint(model: Path, server, limits, max_seconds=None):
    values = {"parameters": parameter_count(model), "disk_bytes": model.stat().st_size,
              "peak_ram_bytes": server.memory}
    checks = {"parameters": values["parameters"] <= limits["max_parameters"],
              "disk": values["disk_bytes"] <= limits["max_disk_bytes"],
              "ram": 0 < values["peak_ram_bytes"] <= limits["max_ram_bytes"] and server.method == "peak"}
    if limits.get("max_seconds_per_question") and max_seconds is not None:
        checks["latency"] = max_seconds <= limits["max_seconds_per_question"]
    return {**values, "memory_method": server.method, "load_seconds": round(server.load_seconds, 2),
            "within_limits": checks, "compliant": all(checks.values()),
            "offline": offline_status(server.process.pid)}


def run(root: Path, config, dataset, model: Path, command, label, limit=None, set_name="dev", prompt_index=0):
    """Closed-book evaluation of one GGUF file with the strict scorer. Recorded in the research log."""
    with ledger.track(root, "evaluate", dataset, label, questions=set_name, model_file=model.name) as record:
        summary = _run(root, config, dataset, model, command, label, limit, set_name, prompt_index)
        record.update(accuracy=summary["accuracy"], mean_reward=summary["mean_reward"], n=summary["n"])
        return summary


def _run(root, config, dataset, model, command, label, limit, set_name, prompt_index):
    if not model.is_file():
        raise ValueError(f"model not found: {model}")
    settings = json.loads((root / "configs" / "eval.json").read_text(encoding="utf-8"))
    templates = [settings["prompt"], *settings.get("prompt_variants", [])]
    if not 0 <= prompt_index < len(templates):
        raise ValueError(f"prompt index must be 0 to {len(templates) - 1}")
    template = templates[prompt_index]
    items, version = load_dev(root / config.students[dataset]["processed_dir"], limit, config.seed, set_name)
    if not items:
        raise ValueError(f"no {set_name} questions")
    suffix = "" if set_name == "dev" else f".{set_name}"
    out = root / "runs" / label / dataset
    out.mkdir(parents=True, exist_ok=True)
    predictions, seconds, tokens, speeds, first = {}, [], 0, [], []
    with Server(command, model, settings["context_tokens"], settings["threads"]) as server:
        for n, q in enumerate(items, 1):
            reply = server.complete(template.replace("{question}", q["question"]), settings["max_tokens"], config.seed)
            predictions[q["question_id"]] = reply["text"]
            seconds.append(reply["seconds"])
            tokens += reply["tokens"]
            if reply["timings"].get("prompt_ms") is not None:
                first.append(reply["timings"]["prompt_ms"] + reply["timings"].get("predicted_per_token_ms", 0))
            if reply["timings"].get("predicted_per_second"):
                speeds.append(reply["timings"]["predicted_per_second"])
            if n % 50 == 0:
                print(f"  {n}/{len(items)}", flush=True)
        foot = footprint(model, server, config.limits, max(seconds))
    rows, summary = strict.score(items, predictions)
    slowest = max(seconds)
    seconds.sort()
    summary.update({
        "label": label, "dataset": dataset, "set": set_name, "dataset_version": version, "limit": limit,
        "model_file": model.name, "model_sha256": file_sha(model), "seed": config.seed,
        "settings": settings, "prompt_index": prompt_index, "prompt_used": template,
        "server_version": _version(command),
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "median_seconds": round(seconds[len(seconds) // 2], 3), "tokens_generated": tokens,
        "p95_seconds": round(seconds[int(0.95 * (len(seconds) - 1))], 3), "max_seconds": round(slowest, 3),
        "ttft_ms_median": round(sorted(first)[len(first) // 2], 1) if first else None,
        "tokens_per_second": round(sum(speeds) / len(speeds), 1) if speeds else None,
        "footprint": foot})
    (out / f"predictions{suffix}.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    # exactly the format the organizers' score.py reads: one object per line with question_id and prediction
    (out / f"predictions_official{suffix}.jsonl").write_text(
        "".join(json.dumps({"question_id": r["question_id"], "prediction": r["prediction"]}, ensure_ascii=False) + "\n"
                for r in rows), encoding="utf-8")
    target = root / "results" / label
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{dataset}{suffix}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
