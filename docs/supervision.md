# Teacher supervision (Phase 4)

Needs Phase 1 (built datasets). Three separate stages; only `generate` talks to the teacher.

## 1. Choose and configure the teacher

Edit `configs/teacher.json`. Any server with the OpenAI chat-completions format works **if it runs on this machine or
in your Colab/Kaggle session** (for example `http://localhost:8000/v1`). Private hosted APIs are prohibited, and the tool
refuses a non-local `base_url`. Fill in `declaration` (checkpoint, revision, hosting, method): the Week 2 brief requires
teachers to be declared, and the declaration is copied into the results summary. Set `base_url` and `model`; if a key is needed, put the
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
`--stage build` again to record the measured precision. Repeat for `repliqa` and `atlas`.
Cost: about two teacher calls per text (one to write, one to check). RepLiQA has many thousands of texts:
start with `--limit`.

## What the pipeline guarantees

- The teacher always receives the source text. It never sees development questions.
- Each question needs evidence: quotes that must appear word for word in the text.
- Answers are bare values (as in the grading), in the six official types: direct, paraphrased and reverse recall,
  two-hop, false premise, UNKNOWN. UNKNOWN is checked against the **whole corpus** (a search finds the closest passages
  and the teacher is asked again), not only the source text. Teacher tokens are counted and logged.
- Questions are rejected if not self-contained, answers too long, numbers/dates ungrounded, or the verifier
  (a second teacher call) disagrees. Unknown questions must be judged absent from the text.
- Questions that repeat a training question, repeat a development question (80% word overlap or more), or repeat
  one another are removed.
- Outputs: `accepted.jsonl`, `rejected.jsonl` (private, git-ignored) and a counts-only summary in `results/`.

## Limits

- The verifier is the same teacher, so shared mistakes can pass. The human audit is the real check.
- "Unknown" cannot be proven; the verifier is a judgement, so audit these closely.
- Facts spread across separate documents (important for Genesis) are covered only if you set `"context": "group"`
  in `configs/supervision/atlas.json` and the documents share a `group` field.
- Quality threshold in the summary (30 judged, 90% ok) is my working assumption, not an organizer rule.
- Plans in `configs/supervision/` are untested starting values.
