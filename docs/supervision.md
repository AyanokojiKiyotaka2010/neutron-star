# Teacher supervision (Phase 4)

Needs Phase 1 (built datasets). Three separate stages; only `generate` talks to the teacher.

## 1. Choose and configure the teacher

Edit `configs/teacher.json`. Any server with the OpenAI chat-completions format works: a local one
(for example `http://localhost:11434/v1`, `http://127.0.0.1:8080/v1`, `http://localhost:1234/v1`) or the shared
teacher environment if the organizers provide one. Set `base_url` and `model`; if a key is needed, put the
**name** of an environment variable in `api_key_env` (never the key itself). No model is chosen for you:
check the organizers' rules first (docs/open_questions.md, question 3).

Student answers never use the teacher. It is only used here, to prepare training data.

## 2. Run

```bash
python -m neutronstar supervise fictionalqa --stage generate --limit 20    # small pilot
python -m neutronstar supervise fictionalqa --stage build
```

Read `data/processed/fictionalqa/supervision/rejected.jsonl` and `results/supervision/fictionalqa.json`.
If the pilot looks right, run `generate` without `--limit` (it resumes after any interruption), then:

```bash
python -m neutronstar supervise fictionalqa --stage build
python -m neutronstar supervise fictionalqa --stage audit
```

Open `audit_sample.jsonl`, set each `verdict` to `"ok"` or `"bad"` (check against the document), then run
`--stage build` again to record the measured precision. Repeat for `repliqa` and `genesis`.
Cost: about two teacher calls per text (one to write, one to check). RepLiQA has many thousands of texts:
start with `--limit`.

## What the pipeline guarantees

- The teacher always receives the source text. It never sees development questions.
- Each question needs evidence: quotes that must appear word for word in the text.
- Questions are rejected if not self-contained, answers too long, numbers/dates ungrounded, or the verifier
  (a second teacher call) disagrees. Unknown questions must be judged absent from the text.
- Questions that repeat a training question, repeat a development question (80% word overlap or more), or repeat
  one another are removed.
- Outputs: `accepted.jsonl`, `rejected.jsonl` (private, git-ignored) and a counts-only summary in `results/`.

## Limits

- The verifier is the same teacher, so shared mistakes can pass. The human audit is the real check.
- "Unknown" cannot be proven; the verifier is a judgement, so audit these closely.
- Facts spread across separate documents (important for Genesis) are covered only if you set `"context": "group"`
  in `configs/supervision/genesis.json` and the documents share a `group` field.
- Quality threshold in the summary (30 judged, 90% ok) is my working assumption, not an organizer rule.
- Plans in `configs/supervision/` are untested starting values.
