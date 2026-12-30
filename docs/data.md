# Data pipeline (Phase 1)

1. Put files in `data/raw/<dataset>/` (json, jsonl, csv or parquet).
2. `python -m neutronstar inspect <file>` shows the columns.
3. Set the file names and column mapping in `configs/data/<dataset>.json`.
4. `python -m neutronstar build` then `python -m neutronstar verify`.

The FictionalQA and RepLiQA mappings follow the public dataset cards. Genesis is deliberately unset.
Outputs in `data/processed/<dataset>/`: documents, train, dev, report.json, manifest.json (checksums and version).

## The Elsewhere Atlas (`atlas`)

`corpus` (90,111 passages) is the training knowledge; `practice` (500 questions with accepted answers) is
evaluation only, never training. It has no training questions: those are built in the next phase from the passages.
Put `corpus.jsonl` and `practice.jsonl` in `data/raw/atlas/` (or run `scripts/download_public.py`).
RepLiQA: use the `repliqa_0` split only; note any earlier use of other splits in your report.

## Guards

- The 18 example questions printed in the brief are in `configs/blocklist.json`. A training question that matches one
  stops the build; teacher questions that match are rejected.
- Official validation questions that overlap training questions stop the build.
- `accepted` lists (alternative correct answers) are kept per question and used by the scorer.

## Split rule

All documents stay in training (they are the knowledge). Only question wordings are held out. Questions
sharing a fact id or wording stay on one side.

## Hand-written development questions

Public data has no labelled false-premise or multi-fact questions. Write them as
`data/raw/<dataset>/dev_extra.jsonl`, one per line, with `question_id`, `doc_id` (may be empty),
`question`, `answer` and `category` (recall, multi_fact, numeric, date, long_document, false_premise, unknown).
Use `UNKNOWN` as the answer when the information is unavailable.

## Limits

- Token counts are estimates (words × 1.3) until a tokenizer is chosen in Phase 2.
- numeric/date/recall labels are pattern-based guesses.
- Never place hidden evaluation questions in `data/raw`.
