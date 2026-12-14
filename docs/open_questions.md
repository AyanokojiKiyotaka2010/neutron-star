# Open questions for the organizers

Write answers in the last column. Until then, the assumption applies.

| # | Question | Working assumption | Answer |
| - | --- | --- | --- |
| 1 | Which dataset files, versions, splits and licenses? | Public versions are reference only; no data is bundled | |
| 2 | Which base models are permitted? | SmolLM2-135M / 360M candidates | |
| 3 | Which teacher, and is there a shared environment? | Unset in configs/teacher.json | |
| 4 | What hardware measures speed and RAM? | An ordinary laptop/desktop CPU | |
| 5 | How are answers matched and scored? | Exact for numbers, dates, UNKNOWN; semantic otherwise | |
| 6 | 1,000 hidden questions per model, or in total? | Plan for 1,000 per model | |
| 7 | Is 350 MB decimal or binary? | 350,000,000 bytes (stricter) | |
| 8 | Is the RAM limit for the model process only? | Whole inference process, peak | |
| 9 | Exact text expected for unavailable answers? | `UNKNOWN` | |
| 10 | Submission deadline and format? | Four-week plan | |

## Public dataset reference (verify against organizer files)

- RepLiQA: the paper (arxiv.org/abs/2406.11811) reports 17,954 documents and 89,770 QA pairs in five splits, about 970 words per document, about 21% unanswerable. Hosted at huggingface.co/datasets/ServiceNow/repliqa.
- FictionalQA: paper at arxiv.org/abs/2506.05639 (fictional events in varied styles, with QA pairs).
- Genesis Knowledge Corpus: event-specific; no public copy checked.

**Main risk:** if the RepLiQA material is large, memorizing it in a model under 500M parameters may be very hard. Get the exact corpus size first.
