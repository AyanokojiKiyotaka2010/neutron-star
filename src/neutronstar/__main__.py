"""Command line: python -m neutronstar {validate,env,inspect,build,verify}. Run from the repository root."""
import argparse
import json
import sys
from pathlib import Path

from . import data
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


def main() -> int:
    parser = argparse.ArgumentParser(prog="neutronstar")
    parser.add_argument("command", choices=["validate", "env", "inspect", "build", "verify"])
    parser.add_argument("target", nargs="?", help="inspect: a data file; build/verify: a dataset name")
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
    report = collect(root)
    text = json.dumps(report, indent=2)
    (root / "docs" / "environment.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
