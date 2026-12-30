"""Evaluate a GGUF model on one dataset's development questions, closed book."""
import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from .engine import Server, offline_status
from .gguf import parameter_count
from .scoring import score


def file_sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_dev(folder: Path, limit, seed):
    """Read dev.jsonl only, after checking it matches its manifest."""
    path = folder / "dev.jsonl"
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if file_sha(path) != manifest["outputs"]["dev.jsonl"]:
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


def footprint(model: Path, server, limits):
    values = {"parameters": parameter_count(model), "disk_bytes": model.stat().st_size,
              "peak_ram_bytes": server.memory}
    checks = {"parameters": values["parameters"] <= limits["max_parameters"],
              "disk": values["disk_bytes"] <= limits["max_disk_bytes"],
              "ram": 0 < values["peak_ram_bytes"] <= limits["max_ram_bytes"] and server.method == "peak"}
    return {**values, "memory_method": server.method, "load_seconds": round(server.load_seconds, 2),
            "within_limits": checks, "compliant": all(checks.values()),
            "offline": offline_status(server.process.pid)}


def run(root: Path, config, dataset, model: Path, command, label, limit=None):
    if not model.is_file():
        raise ValueError(f"model not found: {model}")
    settings = json.loads((root / "configs" / "eval.json").read_text(encoding="utf-8"))
    items, version = load_dev(root / config.students[dataset]["processed_dir"], limit, config.seed)
    if not items:
        raise ValueError("no development questions")
    out = root / "runs" / label / dataset
    out.mkdir(parents=True, exist_ok=True)
    predictions, seconds, tokens, speeds, first = {}, [], 0, [], []
    with Server(command, model, settings["context_tokens"], settings["threads"]) as server:
        for n, q in enumerate(items, 1):
            reply = server.complete(settings["prompt"].replace("{question}", q["question"]),
                                    settings["max_tokens"], config.seed)
            predictions[q["question_id"]] = reply["text"]
            seconds.append(reply["seconds"])
            tokens += reply["tokens"]
            if reply["timings"].get("prompt_ms") is not None:
                first.append(reply["timings"]["prompt_ms"] + reply["timings"].get("predicted_per_token_ms", 0))
            if reply["timings"].get("predicted_per_second"):
                speeds.append(reply["timings"]["predicted_per_second"])
            if n % 50 == 0:
                print(f"  {n}/{len(items)}", flush=True)
        foot = footprint(model, server, config.limits)
    reviews_path = root / "results" / "reviews" / f"{dataset}-{label}.json"
    reviews = json.loads(reviews_path.read_text(encoding="utf-8")) if reviews_path.is_file() else {}
    rows, summary = score(items, predictions, reviews)
    seconds.sort()
    summary.update({
        "label": label, "dataset": dataset, "dataset_version": version, "limit": limit,
        "model_file": model.name, "model_sha256": file_sha(model), "seed": config.seed,
        "settings": settings, "server_version": _version(command),
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "median_seconds": round(seconds[len(seconds) // 2], 3), "tokens_generated": tokens,
        "p95_seconds": round(seconds[int(0.95 * (len(seconds) - 1))], 3),
        "ttft_ms_median": round(sorted(first)[len(first) // 2], 1) if first else None,
        "tokens_per_second": round(sum(speeds) / len(speeds), 1) if speeds else None,
        "human_reviews_applied": len(reviews), "footprint": foot})
    (out / "predictions.jsonl").write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    target = root / "results" / label
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{dataset}.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary
