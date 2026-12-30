"""Table of measured results for one dataset. Only reads results/; invents nothing."""
import json
from pathlib import Path


def table(root: Path, dataset):
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((root / "results").glob(f"*/{dataset}.json"))]
    if not runs:
        return "no evaluated runs yet"
    lines = [f"{'label':24} {'acc':>7} {'reward':>7} {'n':>6} {'RAM MB':>8} {'disk MB':>8} {'tok/s':>6}  compliant"]
    for r in runs:
        foot = r["footprint"]
        lines.append(f"{r['label']:24} {r['accuracy']:7.3f} {r.get('mean_reward', float('nan')):7.3f} {r['n']:6} {foot['peak_ram_bytes'] / 2**20:8.0f} "
                     f"{foot['disk_bytes'] / 1e6:8.0f} {r['tokens_per_second'] or 0:6.1f}  {foot['compliant']}")
    if len({(r["dataset_version"], r["n"], r.get("prompt_used", r["settings"]["prompt"])) for r in runs}) > 1:
        lines.append("WARNING: runs differ in data version, sample size or prompt. Do not compare them.")
    return "\n".join(lines)
