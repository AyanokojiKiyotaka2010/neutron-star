# Quick start

## 0. Install (Python 3.10-3.12)

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -e .
pip install -r requirements/ml.txt                    # training (use a GPU: Colab, Kaggle or local)
pip install -r requirements/data.txt -r requirements/eval.txt
```

On Colab or Kaggle: upload or clone the repository, then run the same commands in a notebook cell
(prefix each with `!`). Use a GPU runtime. Save `models/` and `results/` to Drive or a Kaggle dataset before the
session ends.

## 1. Prove it works (2 minutes, nothing downloaded)

```bash
python -m neutronstar validate
python -m unittest discover -s tests
python -m neutronstar smoketest
```

The smoke test builds a tiny made-up dataset, trains a tiny random model for a few steps, reloads it and generates.
Add `--model some.gguf --server path/to/llama-server` to also test the real engine.
Every stage prints PASS, FAIL or SKIP with the reason. Fix FAILs before anything else.

## 2. Pipeline, per dataset

| Step | Command | Guide |
| --- | --- | --- |
| Data | `python scripts/download_public.py`, `neutronstar build` | docs/data.md |
| Baseline (untouched) | convert, then `neutronstar evaluate ...` | docs/evaluation.md |
| Standard fine-tuning | `neutronstar train DATASET --label ft` | docs/training.md |
| Teacher data | `neutronstar supervise DATASET --stage generate` | docs/supervision.md |
| Distillation | `neutronstar distill DATASET --label dist` | docs/distillation.md |
| Export and limits | `neutronstar quantize`, `compress`, `deploy` | docs/compression.md |
| Research log | `neutronstar ledger` | every run is recorded automatically |

`python -m neutronstar --help` lists all commands.

## Rules to remember (Week 2)

Closed book, CPU, offline, no teacher or retrieval at inference. At most 500M parameters, 600 MB file, 1,792 MiB RAM,
30 s per question. Official validation questions are never used for training or teacher prompts.
