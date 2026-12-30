# Fine-tuning baseline (Phase 3)

Finish Phases 0-2 first: this needs built datasets and a base-model score.

## Install

With an NVIDIA GPU, install the CUDA build first, then the rest:

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements/ml.txt
python -m unittest discover -s tests -v   # phase 3 tests must run, not skip
```

Full training of a 360M model on a CPU is impractically slow. Without a GPU, use a rented or free cloud one.

## Run (FictionalQA first)

```bash
python -m neutronstar train fictionalqa --label check --overfit --base models/base/360m
python -m neutronstar train fictionalqa --label ft-full --base models/base/360m --stop-after 250
python -m neutronstar train fictionalqa --label ft-full --base models/base/360m --resume
python -m neutronstar train fictionalqa --label ft-lora --method lora --base models/base/360m
```

The result is in `models/fictionalqa/<label>/`. Convert and quantize it as in docs/evaluation.md, then:

```bash
python -m neutronstar evaluate fictionalqa --model <q4.gguf> --server <llama-server> --label ft-full --limit 200
python -m neutronstar compare fictionalqa
```

Out of memory: lower `batch_size` and raise `accumulation` by the same factor in `configs/train/`.

## Week 2 additions

- **Prompt formats:** `configs/eval.json` lists several prompt formats; copies of the same training question use
  different ones, so the model does not depend on one wording. Test with `evaluate --prompt-index N`.
- **Packing:** `"pack_documents": true` (used for the short Atlas passages) packs many passages into each sequence.
- **Pinned base model:** set `base_revision` in `configs/students/<dataset>.json` to the approved commit; the run
  records the revision actually loaded.
- **Research log:** every run (also failed or interrupted ones) is appended to `results/ledger.jsonl` with student
  tokens, hardware and time. `python -m neutronstar ledger` prints it. Commit it.

## Fair comparison

Phase 5 must use the same base model, `max_steps`, batch size, accumulation and evaluation sample.
The values in `configs/train/` are untested starting points, not tuned settings.

## Known gap

FictionalQA's public data has no unanswerable questions, so this baseline cannot learn UNKNOWN from it.
