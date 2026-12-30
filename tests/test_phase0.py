import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from neutronstar.config import ConfigError, load_config
from neutronstar.env_check import collect

ROOT = Path(__file__).resolve().parents[1]


class ConfigTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        shutil.copytree(ROOT / "configs", self.root / "configs")

    def edit(self, rel, **changes):
        path = self.root / "configs" / rel
        data = json.loads(path.read_text())
        data.update(changes)
        path.write_text(json.dumps(data))

    def assert_bad(self):
        with self.assertRaises(ConfigError):
            load_config(self.root)

    def test_repo_config_is_valid(self):
        config = load_config(ROOT)
        self.assertEqual(len(config.students), 3)
        self.assertEqual(config.limits["max_ram_bytes"], 1792 * 1024**2)
        self.assertEqual(config.limits["max_disk_bytes"], 600_000_000)

    def test_shared_folder_rejected(self):
        self.edit("students/repliqa.json", processed_dir="data/processed/fictionalqa")
        self.assert_bad()

    def test_nested_folder_rejected(self):
        self.edit("students/atlas.json", output_dir="models/repliqa/atlas")
        self.assert_bad()

    def test_bad_limit_rejected(self):
        self.edit("project.json", limits={"max_parameters": -1})
        self.assert_bad()

    def test_bad_json_rejected(self):
        (self.root / "configs/project.json").write_text("{")
        self.assert_bad()

    def test_missing_student_rejected(self):
        (self.root / "configs/students/atlas.json").unlink()
        self.assert_bad()


class EnvTests(unittest.TestCase):
    def test_report(self):
        report = collect(ROOT)
        self.assertGreater(report["logical_cpus"], 0)
        self.assertGreater(report["free_disk_bytes"], 0)


@unittest.skipUnless((ROOT / ".git").exists() and shutil.which("git"), "needs a git repository")
class IgnoreTests(unittest.TestCase):
    def ignored(self, path):
        return subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT).returncode == 0

    def test_private_files_ignored(self):
        for path in ("data/raw/repliqa/a.json", "data/eval_hidden/q.json",
                     "models/atlas/model.gguf", "runs/1/log.txt"):
            self.assertTrue(self.ignored(path), path)

    def test_placeholders_tracked(self):
        self.assertFalse(self.ignored("data/raw/.gitkeep"))


if __name__ == "__main__":
    unittest.main()
