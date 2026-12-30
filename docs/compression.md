# Compression, benchmarking and packaging (Phase 6)

Needs llama.cpp built (docs/evaluation.md) and a saved model folder (base, fine-tuned or distilled).
Everything below is measured by running the real model; nothing is estimated.

## Setup

In `configs/compression.json` set `llama_cpp_dir` (default `../llama.cpp`) and `convert_python`: the Python of the
separate conversion environment from docs/evaluation.md, for example `../convert-env/Scripts/python.exe` on Windows.
`levels` lists the quantization levels to try. Start with all five, then keep the ones that fit.

## Run (one model at a time; example: the base model on FictionalQA)

```bash
python -m neutronstar quantize fictionalqa --label base --model-dir models/base/360m
python -m neutronstar compress fictionalqa --label base --limit 200
python -m neutronstar deploy fictionalqa --label base --stage select   # picks by mean reward
python -m neutronstar deploy fictionalqa --label base --stage check
```

Repeat with the fine-tuned and distilled model folders (`models/<dataset>/<label>`) and their labels. Use the same
`--limit` for every model you compare. Evaluation results are reused if the file is unchanged; `--again` forces a rerun.

## What you get

- `models/<dataset>/<label>-gguf/`: `f16.gguf` (reference) and one file per level, plus `quantize.json`.
- `results/compression/<dataset>-<label>.json` and `.csv`: per level, size, bits per weight, peak RAM, accuracy,
  accuracy kept relative to f16 (overall and per category), tokens per second, time to first token (as reported by
  the server), median and 95th-percentile response time, compliance, and whether the server held non-local connections.
- `deploy --stage select` copies the most accurate level that **measurably meets every limit** to
  `models/deploy/<dataset>/` with a manifest, and a copy of the manifest in `results/deploy/`. If none qualifies it
  packages nothing and says which limit failed.
- `deploy --stage check` re-verifies the packaged file: checksum, parameters from the file itself, size, recorded RAM.

## How to read the numbers

- Size budget: 600,000,000 bytes at 500M parameters allows about 9.6 bits per parameter, so 8-bit (Q8_0) fits.
  Limits: 600 MB file, 1,792 MiB peak RAM, 30 s per question (Week 2 brief).
- Peak RAM is the whole server process, including the memory-mapped model. It is exact on Linux and Windows. On macOS
  it is only sampled, so a model is never marked compliant there.
- Speed depends on the CPU and thread count (`configs/eval.json`). The organizers' hardware is unknown, so treat
  speed as relative. Close other programs while measuring.
- Accuracy comes from a sample (`--limit`); compare levels only when the sample is identical (the tool checks).
- The offline check lists any non-local connection of the server (needs psutil). Also disconnect your network and
  run once before final submission; the packaged model must still answer.

## Limits of this phase

- No importance-matrix or other advanced quantization; only llama.cpp's standard levels.
- Unverified here: real conversion, real llama.cpp behaviour, real RAM and speed. Only stand-in tools were tested.
