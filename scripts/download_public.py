"""Download the PUBLIC versions of the datasets. Use only the versions the organizers approve.

FictionalQA (MIT): jwkirchenbauer/fictionalqa.  RepLiQA: ServiceNow/repliqa, split repliqa_0 ONLY (Week 2 rule).
The Elsewhere Atlas: aayush-decoder/elsewhere-atlas, configs corpus (training passages) and practice (500 questions).
Needs internet and: pip install -r requirements/data.txt
Record the dataset versions you used (data/processed/<dataset>/manifest.json keeps checksums).
"""
from pathlib import Path

from datasets import load_dataset

FILES = [  # (repository, config, split or None, target file)
    ("jwkirchenbauer/fictionalqa", "fictions", "train", "data/raw/fictionalqa/fictions.jsonl"),
    ("jwkirchenbauer/fictionalqa", "fict_qa", "train", "data/raw/fictionalqa/fict_qa.jsonl"),
    ("ServiceNow/repliqa", None, "repliqa_0", "data/raw/repliqa/repliqa_0.jsonl"),
    ("aayush-decoder/elsewhere-atlas", "corpus", None, "data/raw/atlas/corpus.jsonl"),
    ("aayush-decoder/elsewhere-atlas", "practice", None, "data/raw/atlas/practice.jsonl"),
]

for repo, config, split, target in FILES:
    path = Path(target)
    if path.exists():
        print(f"keeping existing {target}")
        continue
    path.parent.mkdir(parents=True, exist_ok=True)
    dataset = load_dataset(repo, config, split=split) if split else load_dataset(repo, config)
    if hasattr(dataset, "keys"):  # a DatasetDict: take its only (or first) split
        dataset = dataset[next(iter(dataset.keys()))]
    dataset.to_json(target, force_ascii=False)
    print(f"saved {target} ({len(dataset)} rows)")
