"""Command line entry point. Run from the repository root: python -m neutronstar <command> --help"""
import argparse
import json
import re
import sys
from pathlib import Path

from . import compare, compress, data, distill, evaluate, ledger, smoketest, supervise, train
from .config import STUDENTS, ConfigError, load_config
from .engine import EngineError
from .env_check import collect

COMMANDS = {
    "validate": "check the configuration files",
    "env": "record this machine's hardware in docs/environment.json",
    "inspect": "show the columns of a data file (inspect FILE)",
    "build": "build the datasets (all, or one)",
    "verify": "rebuild and compare checksums",
    "supervise": "teacher data for one dataset: --stage generate | build | audit",
    "train": "standard fine-tuning baseline: --label NAME [--method full|lora]",
    "distill": "training with teacher data: --stage kd | train",
    "quantize": "convert a saved model to GGUF levels: --label NAME --model-dir DIR",
    "evaluate": "score one GGUF file: --model F --server S --label NAME [--set dev|validation]",
    "compress": "evaluate every quantization level: --label NAME",
    "deploy": "package or re-check the final model: --stage select | check",
    "compare": "table of evaluated runs for one dataset",
    "ledger": "research log of every run (tokens, hardware, time, failures)",
    "smoketest": "test the whole pipeline on a tiny made-up sample",
}


def fail(message) -> int:
    print(f"ERROR: {message}", file=sys.stderr)
    return 1


def build_parser():
    lines = "\n".join(f"  {name:10} {text}" for name, text in COMMANDS.items())
    parser = argparse.ArgumentParser(prog="neutronstar", formatter_class=argparse.RawDescriptionHelpFormatter,
                                     description="Offline knowledge compression with small language models.",
                                     epilog=f"commands:\n{lines}\n\nDatasets: {', '.join(STUDENTS)}")
    parser.add_argument("command", choices=list(COMMANDS), metavar="command")
    parser.add_argument("target", nargs="?", metavar="dataset", help="a dataset name (inspect: a file)")
    run = parser.add_argument_group("every command")
    run.add_argument("--label", help="short run name, letters digits . _ -")
    run.add_argument("--limit", type=int, help="sample size, or how many items to process")
    run.add_argument("--stage", choices=["generate", "build", "audit", "kd", "train", "select", "check"],
                     help="supervise, distill and deploy have stages")
    model = parser.add_argument_group("evaluation and compression")
    model.add_argument("--model", help="a GGUF file")
    model.add_argument("--server", help="path to llama-server")
    model.add_argument("--set", dest="question_set", choices=["dev", "validation"], default="dev",
                       help="which held-out questions to score (default dev)")
    model.add_argument("--prompt-index", type=int, default=0, help="0 = main prompt, 1+ = another format")
    model.add_argument("--model-dir", help="a saved model folder")
    model.add_argument("--levels", help="comma list, e.g. Q8_0,Q4_K_M")
    model.add_argument("--again", action="store_true", help="re-evaluate even if results exist")
    training = parser.add_argument_group("training")
    training.add_argument("--method", choices=["full", "lora"], help="override the config")
    training.add_argument("--base", help="a local base model folder")
    training.add_argument("--resume", action="store_true", help="continue from the checkpoint")
    training.add_argument("--stop-after", type=int, help="stop early (tests resume)")
    training.add_argument("--overfit", action="store_true", help="memorise 8 answers as a sanity check")
    training.add_argument("--no-kd", action="store_true", help="distill: leave the teacher-logit loss out")
    training.add_argument("--force", action="store_true", help="supervise audit: replace an existing sample")
    return parser


def need_label(parser, args):
    if not args.label:
        parser.error(f"{args.command} needs --label")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", args.label):
        parser.error("--label may use letters, digits, dot, dash and underscore")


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
                      f"dev={report['questions_dev']} validation={report['questions_validation']} "
                      f"issues={report['issues']}")
            elif different := data.verify(folder, files):
                raise data.DataError(f"differs from a fresh build: {different}")
            else:
                print(f"{name}: verified (checksums match, no leakage)")
        except (data.DataError, OSError, KeyError, json.JSONDecodeError) as e:
            print(f"{name}: FAILED - {e}", file=sys.stderr)
            failed += 1
    return 1 if failed else 0


def run_compression(root, config, args, parser) -> int:
    levels = args.levels.split(",") if args.levels else None
    try:
        if args.command == "deploy":
            if args.stage == "select":
                need_label(parser, args)
                result = compress.select(root, config, args.target, args.label)
                print(json.dumps({k: result[k] for k in ("quantization", "size_bytes", "parameters", "peak_ram_bytes",
                                                         "accuracy", "mean_reward", "compliant")}, indent=2))
                return 0
            if args.stage != "check":
                parser.error("deploy needs --stage select or --stage check")
            ok, problems = compress.check(root, config, args.target)
            print(f"{args.target}: {'OK, within all limits' if ok else 'FAILED'}")
            for problem in problems:
                print(f"  - {problem}", file=sys.stderr)
            return 0 if ok else 1
        need_label(parser, args)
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
        return fail(e)


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    root = Path.cwd()
    if args.command == "inspect":
        if not args.target:
            parser.error("inspect needs a file path")
        try:
            print(json.dumps(data.inspect(Path(args.target)), indent=2))
            return 0
        except data.DataError as e:
            return fail(e)
    if args.target and args.target not in STUDENTS:
        parser.error(f"dataset must be one of {STUDENTS}")
    try:
        config = load_config(root)
    except ConfigError as e:
        return fail(e)
    command = args.command
    needs_dataset = {"supervise", "train", "distill", "quantize", "evaluate", "compress", "deploy", "compare"}
    if command in needs_dataset and not args.target:
        parser.error(f"{command} needs a dataset")

    if command == "validate":
        print(f"OK: {len(config.students)} independent student configs, limits valid")
    elif command in ("build", "verify"):
        return run_data(root, config, command, args.target)
    elif command in ("quantize", "compress", "deploy"):
        return run_compression(root, config, args, parser)
    elif command == "compare":
        print(compare.table(root, args.target))
    elif command == "ledger":
        print(ledger.table(root))
    elif command == "smoketest":
        print("smoke test (made-up sample; proves the machinery runs, says nothing about quality)")
        results = smoketest.run(root, args.model, args.server)
        return 1 if any(status == smoketest.FAIL for _, status, _ in results) else 0
    elif command == "evaluate":
        if not (args.model and args.server):
            parser.error("evaluate needs --model and --server")
        need_label(parser, args)
        try:
            result = evaluate.run(root, config, args.target, Path(args.model), [args.server], args.label,
                                  args.limit, args.question_set, args.prompt_index)
        except (EngineError, ValueError, OSError, KeyError) as e:
            return fail(e)
        print(json.dumps({k: result[k] for k in ("accuracy", "mean_reward", "n", "outcomes", "by_category",
                                                 "tokens_per_second", "footprint")}, indent=2))
    elif command == "supervise":
        if args.stage not in ("generate", "build", "audit"):
            parser.error("supervise needs --stage generate, build or audit")
        try:
            if args.stage == "generate":
                result = supervise.generate(root, config, args.target, args.limit)
            elif args.stage == "build":
                result = supervise.build(root, config, args.target)
            else:
                result = supervise.audit(root, config, args.target, args.force)
        except (supervise.TeacherError, ValueError, OSError, KeyError) as e:
            return fail(e)
        print(json.dumps(result, indent=2))
    elif command in ("train", "distill"):
        need_label(parser, args)
        try:
            if command == "distill" and args.stage == "kd":
                result = distill.precompute_kd(root, config, args.target, args.base, args.limit)
            elif command == "distill":
                result = distill.run(root, config, args.target, args.label, args.method, args.base,
                                     args.resume, args.stop_after, not args.no_kd)
            else:
                result = train.run(root, config, args.target, args.label, args.method, args.base,
                                   args.resume, args.stop_after, args.overfit)
        except (ValueError, OSError, KeyError, RuntimeError) as e:
            return fail(e)
        print(json.dumps(result, indent=2))
        return 0 if result.get("passed", True) else 1
    else:  # env
        report = collect(root)
        text = json.dumps(report, indent=2)
        (root / "docs" / "environment.json").write_text(text + "\n", encoding="utf-8")
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
