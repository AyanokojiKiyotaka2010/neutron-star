"""Download the PUBLIC versions of two datasets. Use only if the organizers allow it.

FictionalQA (MIT): jwkirchenbauer/fictionalqa. RepLiQA (CC-BY-4.0): ServiceNow/repliqa.
Needs internet and: pip install -r requirements/data.txt
"""
from pathlib import Path

from datasets import load_dataset

FILES = [
    ("jwkirchenbauer/fictionalqa", "fictions", "train", "data/raw/fictionalqa/fictions.jsonl"),
    ("jwkirchenbauer/fictionalqa", "fict_qa", "train", "data/raw/fictionalqa/fict_qa.jsonl"),
    ("ServiceNow/repliqa", None, "repliqa_0", "data/raw/repliqa/repliqa_0.jsonl"),
]

for repo, config, split, target in FILES:
    path = Path(target)
    if path.exists():
        print(f"keeping existing {target}")
        continue
    path.parent.mkdir(parents=True, exist_ok=True)
    load_dataset(repo, config, split=split).to_json(target, force_ascii=False)
    print(f"saved {target}")
