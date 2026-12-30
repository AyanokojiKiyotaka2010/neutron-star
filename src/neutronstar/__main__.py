"""Command line: python -m neutronstar {validate,env,inspect,build,verify,evaluate,train,compare,supervise,distill,quantize,compress,deploy}. Run from the repository root."""
import argparse
import json
import re
import sys
from pathlib import Path

from . import compare, compress, data, distill, evaluate, supervise, train
from .engine import EngineError
from .config import STUDENTS, ConfigError, load_config
from .env_check import collect


def run_data(root, config, command, target) -> int:
    failed = 0
    for name in [target] if target else STUDENTS:
        student = config.students[name]
        folder = root / student["processed_dir"]
        try:
            files = data.build(root, name, student["raw_dir"], config.seed)
            if command == "build":
                data.write(folder, files)
                report = json.loads(files["report.json"])
                print(f"{name}: OK  documents={report['documents']} train={report['questions_train']} "
                      f"dev={report['questions_dev']} issues={report['issues']}")
            elif different := data.verify(folder, files):
                raise data.DataError(f"differs from a fresh build: {different}")
            else:
                print(f"{name}: verified (checksums match, no leakage)")
        except (data.DataError, OSError, KeyError, json.JSONDecodeError) as e:
            print(f"{name}: FAILED - {e}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


def run_compression(root, config, args, parser) -> int:
    if not args.target:
        parser.error(f"{args.command} needs a dataset")
    levels = args.levels.split(",") if args.levels else None
    try:
        if args.command == "deploy":
            if args.stage == "select":
                if not args.label:
                    parser.error("deploy --stage select needs --label")
                result = compress.select(root, config, args.target, args.label)
                print(json.dumps({k: result[k] for k in ("quantization", "size_bytes", "parameters", "peak_ram_bytes",
                                                         "accuracy", "compliant")}, indent=2))
                return 0
            if args.stage != "check":
                parser.error("deploy needs --stage select or --stage check")
            ok, problems = compress.check(root, config, args.target)
            print(f"{args.target}: {'OK, within all limits' if ok else 'FAILED'}")
            for problem in problems:
                print(f"  - {problem}", file=sys.stderr)
            return 0 if ok else 1
        if not args.label:
            parser.error(f"{args.command} needs --label")
        settings = compress.load_settings(root)
        if args.command == "quantize":
            if not args.model_dir:
                parser.error("quantize needs --model-dir")
            found = compress.tools(root, settings, ("convert", "quantize"))
            result = compress.quantize(root, args.target, args.label, Path(args.model_dir),
                                       found["convert"], found["quantize"], levels)
            print(json.dumps(result["files"], indent=2))
        else:
            server = [args.server] if args.server else compress.tools(root, settings, ("server",))["server"]
            result = compress.report(root, config, args.target, args.label, server, levels, args.limit, args.again)
            print(compress.table(result))
        return 0
    except (compress.ToolError, EngineError, ValueError, OSError, KeyError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1


def main() -> int:
    parser = argparse.ArgumentParser(prog="neutronstar")
    parser.add_argument("command", choices=["validate", "env", "inspect", "build", "verify", "evaluate", "train", "compare", "supervise", "distill", "quantize", "compress", "deploy"])
    parser.add_argument("target", nargs="?", help="inspect: a data file; other commands: a dataset name")
    parser.add_argument("--model", help="evaluate: GGUF file")
    parser.add_argument("--server", help="evaluate: path to llama-server")
    parser.add_argument("--label", help="evaluate: short run name, e.g. base-360m-q4")
    parser.add_argument("--limit", type=int, help="evaluate: sample size; supervise generate / distill kd: how many items")
    parser.add_argument("--method", choices=["full", "lora"], help="train: override the config")
    parser.add_argument("--base", help="train: local base model folder")
    parser.add_argument("--resume", action="store_true", help="train: continue from the checkpoint")
    parser.add_argument("--stop-after", type=int, help="train: stop early to test resume")
    parser.add_argument("--overfit", action="store_true", help="train: memorise 8 answers as a sanity check")
    parser.add_argument("--stage", choices=["generate", "build", "audit", "kd", "train", "select", "check"],
                        help="supervise: generate|build|audit; distill: kd|train; deploy: select|check")
    parser.add_argument("--model-dir", help="quantize: saved model folder")
    parser.add_argument("--levels", help="quantize/compress: comma list, e.g. Q8_0,Q4_K_M")
    parser.add_argument("--again", action="store_true", help="compress: re-evaluate even if results exist")
    parser.add_argument("--no-kd", action="store_true", help="distill: leave teacher-logit loss out")
    parser.add_argument("--force", action="store_true", help="supervise audit: replace an existing sample")
    args = parser.parse_args()
    root = Path.cwd()
    if args.command == "inspect":
        if not args.target:
            parser.error("inspect needs a file path")
        try:
            print(json.dumps(data.inspect(Path(args.target)), indent=2))
        except data.DataError as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        return 0
    if args.target and args.target not in STUDENTS:
        parser.error(f"dataset must be one of {STUDENTS}")
    try:
        config = load_config(root)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if args.command == "validate":
        print(f"OK: {len(config.students)} independent student configs, limits valid")
        return 0
    if args.command in ("build", "verify"):
        return run_data(root, config, args.command, args.target)
    if args.command == "evaluate":
        if not (args.target and args.model and args.server and args.label):
            parser.error("evaluate needs a dataset, --model, --server and --label")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.label):
            parser.error("--label may use letters, digits, dot, dash and underscore")
        try:
            result = evaluate.run(root, config, args.target, Path(args.model), [args.server],
                                  args.label, args.limit)
        except (EngineError, ValueError, OSError, KeyError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(json.dumps({k: result[k] for k in ("accuracy", "n", "needs_review", "by_category",
                          "tokens_per_second", "footprint")}, indent=2))
        return 0
    if args.command == "supervise":
        if not (args.target and args.stage):
            parser.error("supervise needs a dataset and --stage generate|build|audit")
        try:
            if args.stage == "generate":
                result = supervise.generate(root, config, args.target, args.limit)
            elif args.stage == "build":
                result = supervise.build(root, config, args.target)
            else:
                result = supervise.audit(root, config, args.target, args.force)
        except (supervise.TeacherError, ValueError, OSError, KeyError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2))
        return 0
    if args.command in ("quantize", "compress", "deploy"):
        return run_compression(root, config, args, parser)
    if args.command == "distill":
        if not (args.target and args.label):
            parser.error("distill needs a dataset and --label")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.label):
            parser.error("--label may use letters, digits, dot, dash and underscore")
        try:
            if args.stage == "kd":
                result = distill.precompute_kd(root, config, args.target, args.base, args.limit)
            else:
                result = distill.run(root, config, args.target, args.label, args.method, args.base,
                                     args.resume, args.stop_after, not args.no_kd)
        except (ValueError, OSError, KeyError, RuntimeError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2))
        return 0
    if args.command == "compare":
        if not args.target:
            parser.error("compare needs a dataset")
        print(compare.table(root, args.target))
        return 0
    if args.command == "train":
        if not (args.target and args.label):
            parser.error("train needs a dataset and --label")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.label):
            parser.error("--label may use letters, digits, dot, dash and underscore")
        try:
            result = train.run(root, config, args.target, args.label, args.method, args.base,
                               args.resume, args.stop_after, args.overfit)
        except (ValueError, OSError, KeyError, RuntimeError) as e:
            print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print(json.dumps(result, indent=2))
        return 0 if result.get("passed", True) else 1
    report = collect(root)
    text = json.dumps(report, indent=2)
    (root / "docs" / "environment.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
