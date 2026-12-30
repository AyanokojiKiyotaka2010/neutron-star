# Knowledge distillation (Phase 5)

Needs Phase 3 (baseline trained and evaluated) and Phase 4 (`accepted.jsonl` built and audited).

## Methods

| Method | Status | Why |
| --- | --- | --- |
| Response-based | Implemented | The teacher is an API-style model with its own tokenizer, so only its written answers transfer. The student trains on documents, human questions and the accepted teacher questions (a fresh training signal: UNKNOWN, false premises, reworded facts). |
| Logit-based | Implemented, optional | Needs a local teacher with the **same tokenizer** as the student (checked at run time, for example a larger model of the same family). The teacher reads the document and the question; its top-k next-token probabilities on the answer are stored. The student sees only the question. Loss: `CE + weight * T^2 * KL(teacher || student)` over the top-k, renormalised. |
| Feature-based | Not implemented | Teacher and student hidden sizes differ, so it needs extra projection layers and a local teacher. Without evidence that logits are not enough, it adds complexity for no stated gain. |

Which setting is best is not known until measured. Nothing here claims an optimal configuration.

## Fair comparison with the Phase 3 baseline

Same: base model, tokenizer, optimizer, learning rate, `max_steps`, batch size, accumulation, seed, evaluation sample,
prompt (all read from `configs/train/` and `configs/eval.json`).
Different, on purpose: extra teacher questions (`teacher_repeat` copies each) and, optionally, the KD loss.
Because the data is larger, equal steps mean fewer passes over the documents. The run record states the epochs.

## Run (FictionalQA first)

```bash
# A. response-based
python -m neutronstar distill fictionalqa --label dist-resp --no-kd --base models/base/360m
# B. add teacher logits: set kd.enabled and kd.teacher_path in configs/distill/fictionalqa.json, then
python -m neutronstar distill fictionalqa --label x --stage kd --limit 200 --base models/base/360m   # pilot
python -m neutronstar distill fictionalqa --label x --stage kd --base models/base/360m              # full, resumable
python -m neutronstar distill fictionalqa --label dist-kd --base models/base/360m
```

Resume an interrupted run with `--resume` and the same label. Then convert, quantize and evaluate exactly as in
docs/evaluation.md with the labels `dist-resp` and `dist-kd`, and run `python -m neutronstar compare fictionalqa`.

Training logs show `ce` (student loss) and `kd` (distillation loss) separately. Temperature, weight, top-k and data
sizes are recorded in `results/<label>/<dataset>.train.json`.

## Costs and limits

- The kd stage is one teacher pass per question; it can take hours for tens of thousands of questions. Use `--limit`.
- Logit distillation uses the first document of a context only (document-level contexts are the default).
- Examples without stored logits train with plain CE; the run record counts how many had them.
- Defaults (`teacher_repeat` 2, temperature 2.0, weight 1.0, top-k 20) are untested starting values.
