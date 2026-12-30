"""Load and validate project configuration."""
import json
from dataclasses import dataclass
from pathlib import Path

STUDENTS = ("fictionalqa", "repliqa", "atlas")
LIMIT_KEYS = ("max_parameters", "max_disk_bytes", "max_ram_bytes", "max_seconds_per_question")
PATH_KEYS = ("raw_dir", "processed_dir", "output_dir")


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Config:
    seed: int
    limits: dict
    students: dict


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ConfigError(f"missing config file: {path}") from None
    except json.JSONDecodeError as e:
        raise ConfigError(f"invalid JSON in {path}: {e}") from None
    if not isinstance(data, dict):
        raise ConfigError(f"{path} must contain a JSON object")
    return data


def load_config(root: Path) -> Config:
    project = _read(root / "configs" / "project.json")
    limits = project.get("limits", {})
    for key in LIMIT_KEYS:
        if type(limits.get(key)) is not int or limits[key] <= 0:
            raise ConfigError(f"limits.{key} must be a positive integer")
    if type(project.get("seed")) is not int:
        raise ConfigError("seed must be an integer")

    students, used = {}, []
    for name in STUDENTS:
        cfg = _read(root / "configs" / "students" / f"{name}.json")
        if cfg.get("name") != name:
            raise ConfigError(f"{name}.json: name must be '{name}'")
        for key in PATH_KEYS:
            value = cfg.get(key)
            if not isinstance(value, str) or not value:
                raise ConfigError(f"{name}.json: {key} is required")
            path = (root / value).resolve()
            # Students must never share, or nest inside, each other's folders.
            for owner, other in used:
                if owner != name and (path == other or other in path.parents or path in other.parents):
                    raise ConfigError(f"{name} and {owner} overlap at {value}")
            used.append((name, path))
        students[name] = cfg
    return Config(project["seed"], limits, students)
