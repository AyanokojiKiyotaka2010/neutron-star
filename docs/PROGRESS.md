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

## Next: Phase 2, evaluation and base-model baseline
