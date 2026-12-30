# Progress log

## Phase 0: setup and open questions (2026-12-14): code complete, awaiting inputs

Built: repository structure, JSON configs with validation, environment check, tests, pinned ML requirements, inventory, open questions.

Remaining before Phase 0 is closed:
- [ ] Run setup on the real machine; commit docs/environment.json
- [ ] Send docs/open_questions.md to the organizers (or accept the assumptions)
- [ ] Obtain the three datasets

Not verified: installing requirements/ml.txt; Windows and macOS.

## Phase 1: data pipeline (2026-12-14): code complete, not yet run on real data

Built: loaders, column mapping, validation, dedup, group-aware train/dev split, reports, checksummed
manifests, inspect/build/verify commands, public-data download script.

Remaining before Phase 1 is closed:
- [ ] Run download (or add organizer files), build and verify; review each report.json
- [ ] Map the Genesis corpus once files exist
- [ ] Write dev_extra.jsonl (false-premise, multi-fact, long-document, unknown)

Not verified: download script, parquet loading, real dataset contents.

## Phase 2: evaluation and baseline (2026-12-14): tooling complete, baseline NOT yet measured

Built: rule-based scorer with review flags, llama-server engine, GGUF parameter count, footprint checks,
`evaluate` command. Provisional base model: SmolLM2-360M (about 362M parameters). Third-party GGUF listings
show about 271 MB at Q4_K_M (fits) and 386 MB at Q8_0 (too big). RAM is unmeasured.

Remaining before Phase 2 is closed:
- [ ] Convert and quantize the untouched model (docs/evaluation.md)
- [ ] Evaluate it on the three dev sets; commit results/
- [ ] Hand-check flagged answers; confirm or change the architecture

Not verified: real llama-server, real model files, Windows/macOS memory measurement.

## Phase 3: fine-tuning baseline (2026-12-14): code written, training NEVER run

Built: example preparation, full/LoRA training loop, checkpoints, exact resume, overfit check, model export,
compare command. No student has been trained. Phases 0-3 are still to be run on real hardware, in order.

Remaining before Phase 3 is closed:
- [ ] Unit tests pass with torch installed (they exercise the real loop on a tiny random model)
- [ ] Overfit check, then full vs LoRA on FictionalQA; then RepLiQA and Genesis
- [ ] Evaluate all three against base; fix the training budget for Phase 5

## Phase 4: teacher supervision (2026-12-14): code written, no teacher ever run

Built: configurable OpenAI-style teacher client, generate / build / audit stages, grounding checks, verifier call,
dev-overlap filter, resume and failure handling, coverage and rejection summary. Tested with a stand-in server only.

Remaining before Phase 4 is closed:
- [ ] Organizers confirm which teacher is allowed; set configs/teacher.json
- [ ] Pilot on each dataset, read the rejections, then full generation
- [ ] Human audit of 50 per dataset; record the precision

## Phase 5: knowledge distillation (2026-12-20): code written, never trained

Built: response-based distillation (teacher questions added to training), optional top-k logit context distillation
with a same-tokenizer local teacher, separate CE/KD logging, distill command, docs. Feature-based not implemented
(reason in docs/distillation.md). Pure-Python parts tested; the KD maths and training run only in torch tests that
have not been executed yet.

Remaining before Phase 5 is closed:
- [ ] torch tests pass on the laptop (they check the loss against a hand calculation)
- [ ] Train dist-resp, optionally dist-kd, for FictionalQA; then RepLiQA and Genesis
- [ ] Evaluate against base and fine-tuned on identical questions; report negative results too

## Phase 6: compression and benchmarking (2026-12-20): code written, no real model quantized

Built: quantize (convert + levels), compress (benchmark every level on identical questions, accuracy retention,
speed, RAM, CSV/JSON report), deploy select/check (packaging only if all limits are measured as met), GGUF
metadata reader, time-to-first-token / p95 / offline-connection fields in evaluate. Tested with stand-in tools.

Remaining before Phase 6 is closed:
- [ ] Real quantize + compress on a saved model (start with the base model)
- [ ] Confirm peak RAM and size per level on the laptop; pick the final level per dataset
- [ ] deploy select and check pass for all three datasets

## Phase 7 (revised): Week 2 realignment (2026-12-21): code written, nothing run on real hardware

Why: the Week 2 brief changed limits, grading, datasets and deliverables (see conversation notes).
Built: limits 600 MB / 1,792 MiB / 1,024 ctx / 64 tokens / 30 s; strict scorer with mean reward and official-format
prediction export; Atlas (`atlas`, replaces `genesis`) with practice questions as evaluation only; official
validation file support; blocklist of the brief's example questions; corpus-wide UNKNOWN check; open-model teacher
declaration (hosted APIs refused) with token counts; prompt-format variants and packing in training; research log
(`ledger`); pinned base revisions; one-command smoke test; tidier CLI; quick start.
Parked: the offline app (not required this milestone); partial code is not in the repository.

Remaining before this phase is closed:
- [ ] Run `python -m neutronstar smoketest` and the unit tests (torch tests included) on Colab or the laptop
- [ ] Download the datasets, `build`, read the three reports
- [ ] Replace `genesis` leftovers: delete configs/*/genesis.json after applying the zip

Still open (ask the organizers): approved base models and revisions; the approved FictionalQA corpus link; runtime and
prompt-format instructions; the format and location of the official validation files. Limits, grading and the
UNKNOWN rule are answered by the Week 2 brief. (docs/open_questions.md is left untouched by this zip.)

## Next: Phase 8, Atlas knowledge representation (facts, verified questions, six question types)
