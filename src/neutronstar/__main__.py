"""Command line: python -m neutronstar {validate,env}. Run from the repository root."""
import argparse
import json
import sys
from pathlib import Path

from .config import ConfigError, load_config
from .env_check import collect


def main() -> int:
    parser = argparse.ArgumentParser(prog="neutronstar")
    parser.add_argument("command", choices=["validate", "env"])
    args = parser.parse_args()
    root = Path.cwd()
    try:
        config = load_config(root)
    except ConfigError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    if args.command == "validate":
        print(f"OK: {len(config.students)} independent student configs, limits valid")
        return 0
    report = collect(root)
    text = json.dumps(report, indent=2)
    (root / "docs" / "environment.json").write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
