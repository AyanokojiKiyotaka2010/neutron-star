# Neutron Star

Three independent small language models that answer from learned knowledge, offline.
Status and next steps: [docs/PROGRESS.md](docs/PROGRESS.md). Start here: [docs/quickstart.md](docs/quickstart.md).

## Setup (Python 3.10–3.12, run from the repository root)

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
python -m neutronstar validate
python -m unittest discover -s tests -v
python -m neutronstar env        # writes docs/environment.json
```

Setup needs internet once (build tools). ML packages (`requirements/ml.txt`) are not needed until Phase 2.

Data pipeline: [docs/data.md](docs/data.md).

Evaluation: [docs/evaluation.md](docs/evaluation.md).

Fine-tuning: [docs/training.md](docs/training.md).

Teacher supervision: [docs/supervision.md](docs/supervision.md).

Distillation: [docs/distillation.md](docs/distillation.md).

Compression and packaging: [docs/compression.md](docs/compression.md).

## Layout

`configs/` settings · `src/neutronstar/` code · `tests/` tests · `data/`, `models/`, `runs/` local only, never committed.
