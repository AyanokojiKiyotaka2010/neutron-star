"""Phase 6: quantize, benchmark every level against the same questions, select, package, re-check."""
import csv
import json
import re
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from . import evaluate
from .gguf import describe, parameter_count

LEVEL = re.compile(r"^(Q[2-8]_(?:K(?:_[SML])?|[01])|IQ[1-4]_[A-Z]+)$")
RAM_METHODS_NOTE = "peak RAM is exact on Linux and Windows, only sampled on macOS (then never compliant)"


class ToolError(RuntimeError):
    pass


def load_settings(root: Path):
    cfg = json.loads((root / "configs" / "compression.json").read_text(encoding="utf-8"))
    if not isinstance(cfg.get("llama_cpp_dir"), str):
        raise ValueError("compression.json: llama_cpp_dir is required")
    if not isinstance(cfg.get("levels"), list) or not cfg["levels"]:
        raise ValueError("compression.json: levels must be a list")
    bad = [x for x in cfg["levels"] if not LEVEL.match(str(x))]
    if bad:
        raise ValueError(f"unknown quantization level(s): {bad}")
    if cfg.get("reference") not in (None, "f16"):
        raise ValueError("reference must be f16 or null")
    return cfg


def find_tool(llama_dir: Path, name):
    for rel in (f"build/bin/Release/{name}.exe", f"build/bin/{name}.exe", f"build/bin/{name}",
                f"build/bin/Release/{name}"):
        if (llama_dir / rel).is_file():
            return str(llama_dir / rel)
    raise ValueError(f"{name} not found under {llama_dir}/build: build llama.cpp first (docs/evaluation.md)")


def tools(root: Path, settings, wanted):
    """Commands named in `wanted` (convert, quantize, server), found via configs/compression.json."""
    llama = (root / settings["llama_cpp_dir"]).resolve()
    found = {}
    if "convert" in wanted:
        script = llama / "convert_hf_to_gguf.py"
        if not script.is_file():
            raise ValueError(f"{script} not found: clone llama.cpp (docs/evaluation.md)")
        found["convert"] = [settings.get("convert_python") or "python", str(script)]
    if "quantize" in wanted:
        found["quantize"] = [find_tool(llama, "llama-quantize")]
    if "server" in wanted:
        found["server"] = [find_tool(llama, "llama-server")]
    return found


def _run(command):
    try:
        done = subprocess.run(command, capture_output=True, text=True)
    except OSError as e:
        raise ToolError(f"cannot run {command[0]}: {e}") from None
    if done.returncode:
        tail = (done.stdout + done.stderr)[-1500:]
        raise ToolError(f"{Path(command[0]).name} failed (exit {done.returncode}):\n{tail}")


def _commit(directory: Path):
    try:
        done = subprocess.run(["git", "-C", str(directory), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
        return done.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def quantize(root: Path, dataset, label, model_dir: Path, convert, quantizer, levels=None):
    settings = load_settings(root)
    levels = levels or settings["levels"]
    if bad := [x for x in levels if not LEVEL.match(x)]:
        raise ValueError(f"unknown quantization level(s): {bad}")
    if not (model_dir / "config.json").is_file():
        raise ValueError(f"{model_dir} is not a saved model folder (no config.json)")
    out = root / "models" / dataset / f"{label}-gguf"
    out.mkdir(parents=True, exist_ok=True)
    reference = out / "f16.gguf"
    if not reference.is_file():
        _run([*convert, str(model_dir), "--outtype", "f16", "--outfile", str(reference)])
    files = {"f16": reference}
    for level in levels:
        target = out / f"{level}.gguf"
        if not target.is_file():
            _run([*quantizer, str(reference), str(target), level])
        files[level] = target
    record = {"model_dir": str(model_dir), "llama_cpp_commit": _commit((root / settings["llama_cpp_dir"]).resolve()),
              "files": {}}
    for name, path in files.items():
        params = parameter_count(path)
        record["files"][name] = {"bytes": path.stat().st_size, "parameters": params,
                                 "bits_per_weight": round(path.stat().st_size * 8 / params, 2),
                                 "sha256": evaluate.file_sha(path)}
    (out / "quantize.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record


def _comparable(summaries):
    keys = {(s["n"], s["dataset_version"], s.get("prompt_used", s["settings"]["prompt"])) for s in summaries}
    if len(keys) > 1:
        raise ValueError("levels were evaluated on different samples or prompts; rerun with --again and one --limit")


def report(root: Path, config, dataset, label, command, levels=None, limit=None, again=False):
    settings = load_settings(root)
    folder = root / "models" / dataset / f"{label}-gguf"
    names = (["f16"] if settings["reference"] else []) + (levels or settings["levels"])
    summaries, missing = [], []
    for name in names:
        path = folder / f"{name}.gguf"
        if not path.is_file():
            missing.append(name)
            continue
        run_label = f"{label}-{name.lower()}"
        saved = root / "results" / run_label / f"{dataset}.json"
        old = json.loads(saved.read_text(encoding="utf-8")) if saved.is_file() else None
        if not again and old and old.get("limit") == limit and old["model_sha256"] == evaluate.file_sha(path):
            summary = old
        else:
            print(f"evaluating {name} ...", flush=True)
            summary = evaluate.run(root, config, dataset, path, command, run_label, limit)
        summary["level"], summary["model_path"] = name, path.relative_to(root).as_posix()
        summaries.append(summary)
    if not summaries:
        raise ValueError(f"no GGUF files in {folder}: run quantize first")
    _comparable(summaries)
    ref = next((s for s in summaries if s["level"] == "f16"), None)
    entries = []
    for s in summaries:
        foot = s["footprint"]
        retention = lambda a, b: round(a / b, 4) if b else None
        entries.append({
            "level": s["level"], "run_label": s["label"], "model_path": s["model_path"],
            "size_bytes": foot["disk_bytes"], "size_mb": round(foot["disk_bytes"] / 1e6, 1),
            "bits_per_weight": round(foot["disk_bytes"] * 8 / foot["parameters"], 2),
            "peak_ram_mb": round(foot["peak_ram_bytes"] / 2 ** 20, 1), "memory_method": foot["memory_method"],
            "accuracy": s["accuracy"], "mean_reward": s["mean_reward"], "retention_vs_f16": retention(s["accuracy"], ref["accuracy"]) if ref else None,
            "category_accuracy": {c: v["accuracy"] for c, v in s["by_category"].items()},
            "category_retention": {c: retention(v["accuracy"], ref["by_category"][c]["accuracy"])
                                   for c, v in s["by_category"].items() if ref and c in ref["by_category"]},
            "tokens_per_second": s["tokens_per_second"], "ttft_ms": s.get("ttft_ms_median"),
            "median_seconds": s["median_seconds"], "p95_seconds": s.get("p95_seconds"), "max_seconds": s.get("max_seconds"),
            "compliant": foot["compliant"], "checks": foot["within_limits"], "offline": foot.get("offline")})
    result = {"dataset": dataset, "label": label, "n": summaries[0]["n"], "limit": limit,
              "dataset_version": summaries[0]["dataset_version"], "threads": summaries[0]["settings"]["threads"],
              "skipped_missing": missing, "note": RAM_METHODS_NOTE, "levels": entries}
    target = root / "results" / "compression"
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{dataset}-{label}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    columns = ["level", "size_mb", "bits_per_weight", "peak_ram_mb", "accuracy", "mean_reward", "retention_vs_f16",
               "tokens_per_second", "ttft_ms", "median_seconds", "p95_seconds", "max_seconds", "compliant"]
    with (target / f"{dataset}-{label}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        writer.writerows([[e[c] for c in columns] for e in entries])
    return result


def table(result):
    lines = [f"{'level':8} {'MB':>7} {'bits':>5} {'RAM MB':>7} {'acc':>6} {'reward':>7} {'kept':>6} {'tok/s':>6} {'ttft ms':>8}  ok"]
    for e in result["levels"]:
        lines.append(f"{e['level']:8} {e['size_mb']:7.1f} {e['bits_per_weight']:5.2f} {e['peak_ram_mb']:7.0f} "
                     f"{e['accuracy']:6.3f} {e['mean_reward']:7.3f} {e['retention_vs_f16'] if e['retention_vs_f16'] is not None else float('nan'):6.3f} "
                     f"{e['tokens_per_second'] or 0:6.1f} {e['ttft_ms'] or 0:8.0f}  {e['compliant']}")
    return "\n".join(lines) + f"\n(n={result['n']} questions, {result['threads']} threads; {result['note']})"


def select(root: Path, config, dataset, label):
    """Pick the most accurate level that measurably meets every limit, then package it."""
    path = root / "results" / "compression" / f"{dataset}-{label}.json"
    if not path.is_file():
        raise ValueError(f"{path} not found: run compress first")
    result = json.loads(path.read_text(encoding="utf-8"))
    ok = [e for e in result["levels"] if e["compliant"]]
    if not ok:
        reasons = "; ".join(f"{e['level']}: failed {[k for k, v in e['checks'].items() if not v]}" for e in result["levels"])
        raise ValueError(f"no level meets all limits ({reasons}). Nothing was packaged. "
                         "Use a smaller model, a lower level, or check the RAM method on this OS.")
    best = sorted(ok, key=lambda e: (-e["mean_reward"], -e["accuracy"], e["size_bytes"]))[0]
    summary = json.loads((root / "results" / best["run_label"] / f"{dataset}.json").read_text(encoding="utf-8"))
    source = root / best["model_path"]
    target = root / "models" / "deploy" / dataset
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target / "model.gguf")
    sha = evaluate.file_sha(target / "model.gguf")
    if sha != summary["model_sha256"]:
        raise ValueError("copied file differs from the evaluated file; nothing packaged")
    info, foot = describe(target / "model.gguf"), summary["footprint"]
    manifest = {
        "dataset": dataset, "source_label": label, "quantization": best["level"], "file": "model.gguf",
        "sha256": sha, "size_bytes": foot["disk_bytes"], "parameters": info["parameters"],
        "architecture": info["architecture"], "name": info["name"], "peak_ram_bytes": foot["peak_ram_bytes"],
        "memory_method": foot["memory_method"], "accuracy": summary["accuracy"], "questions_evaluated": summary["n"],
        "mean_reward": summary["mean_reward"], "by_category": summary["by_category"], "dataset_version": summary["dataset_version"],
        "tokens_per_second": summary["tokens_per_second"], "ttft_ms": summary.get("ttft_ms_median"),
        "median_seconds": summary["median_seconds"], "max_seconds": summary.get("max_seconds"), "limits": config.limits, "checks": foot["within_limits"],
        "compliant": foot["compliant"], "offline_check": foot.get("offline"),
        "server_version": summary["server_version"], "prompt": summary.get("prompt_used", summary["settings"]["prompt"]),
        "generation": {"max_tokens": summary["settings"]["max_tokens"], "temperature": 0,
                       "context_tokens": summary["settings"]["context_tokens"], "threads": summary["settings"]["threads"]},
        "date": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    text = json.dumps(manifest, indent=2) + "\n"
    (target / "manifest.json").write_text(text, encoding="utf-8")
    public = root / "results" / "deploy"
    public.mkdir(parents=True, exist_ok=True)
    (public / f"{dataset}.json").write_text(text, encoding="utf-8")
    return manifest


def check(root: Path, config, dataset):
    """Re-verify a packaged model from the file itself. Returns (ok, problems)."""
    folder = root / "models" / "deploy" / dataset
    try:
        manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False, ["no manifest: run deploy --stage select first"]
    model, problems, limits = folder / manifest["file"], [], config.limits
    if not model.is_file():
        return False, ["model file missing"]
    if model.stat().st_size != manifest["size_bytes"] or evaluate.file_sha(model) != manifest["sha256"]:
        problems.append("file differs from the evaluated one")
    try:
        params = parameter_count(model)
    except ValueError as e:
        return False, [f"unreadable GGUF: {e}"]
    if params > limits["max_parameters"]:
        problems.append(f"{params} parameters is over the limit")
    if model.stat().st_size > limits["max_disk_bytes"]:
        problems.append(f"{model.stat().st_size} bytes is over the limit")
    if manifest["memory_method"] != "peak" or not 0 < manifest["peak_ram_bytes"] <= limits["max_ram_bytes"]:
        problems.append("measured peak RAM missing or over the limit")
    if manifest.get("offline_check") and manifest["offline_check"].get("non_loopback"):
        problems.append(f"server used non-local connections: {manifest['offline_check']['non_loopback']}")
    return not problems, problems
