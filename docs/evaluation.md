# Evaluation and base-model baseline (Phase 2)

Needs Git, CMake and a C++ compiler. Run from the repository root.

```bash
git clone https://github.com/ggml-org/llama.cpp ../llama.cpp
cmake -S ../llama.cpp -B ../llama.cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build ../llama.cpp/build --config Release -j
git -C ../llama.cpp rev-parse HEAD     # record this commit

# separate environment for conversion, so it cannot disturb the project packages
python -m venv ../convert-env
source ../convert-env/bin/activate     # Windows: ..\convert-env\Scripts\activate
pip install -r ../llama.cpp/requirements/requirements-convert_hf_to_gguf.txt
python -c "from huggingface_hub import snapshot_download as d; d('HuggingFaceTB/SmolLM2-360M', local_dir='models/base/360m', allow_patterns=['*.json','*.safetensors','*.txt'])"
python ../llama.cpp/convert_hf_to_gguf.py models/base/360m --outtype f16 --outfile models/base/360m-f16.gguf
deactivate
../llama.cpp/build/bin/llama-quantize models/base/360m-f16.gguf models/base/360m-q4km.gguf Q4_K_M
```

Then, with the project environment active (`pip install -r requirements/eval.txt`):

```bash
python -m neutronstar evaluate fictionalqa --model models/base/360m-q4km.gguf \
  --server ../llama.cpp/build/bin/llama-server --label base-360m-q4 --limit 200
```

Repeat for `repliqa` and `atlas`. On Windows the programs are in `build\bin\Release\` and end in `.exe`.
Use the same `--limit`, settings and data version for every model you compare. Drop `--limit` for final numbers.

## Scoring (Week 2 rules)

Strict and deterministic, like the organizers' checker: no fuzzy matching, no partial credit.

| Prediction | Answerable question | Genuinely unknown |
| --- | --- | --- |
| Accepted value | +1 | n/a |
| `UNKNOWN` | 0 | +1 |
| Anything else, blank or invalid | -0.125 | -0.125 |

Normalisation: case, extra spaces, final `. ! ?`, typographic apostrophes, accents, equivalent numbers and
supported unit conversions (1000 W = 1 kW). Units may be dropped only where an accepted variant allows it.
Extra words ("The answer is X") fail. The headline number is the **mean reward**; accuracy is shown next to it.

This is our reading of the brief. Run the organizers' `score.py` on `runs/<label>/<dataset>/predictions_official.jsonl`
(one `{"question_id", "prediction"}` per line) as the final word, and report any difference.

Questions: `--set dev` (default) scores the practice/dev questions. `--set validation` scores the organizers'
validation file once you place it in `data/raw/<dataset>/` and set `validation` in `configs/data/<dataset>.json`.
Validation questions are for evaluation and model selection only, never training or teacher prompts.
`--prompt-index 1..4` tests the other prompt formats from `configs/eval.json`, to check robustness.

Inference settings follow the brief: 4 threads, 1,024-token context, greedy, up to 64 tokens, 30 s per question.
The slowest question must stay within 30 s or the model is not marked compliant.

## Outputs

`results/<label>/<dataset>.json` (commit this: scores, versions, checksums, speed, limits) and
`runs/.../predictions.jsonl` (local only). `compliant` is true only if parameters, file size, measured
peak RAM and the slowest question all pass.
Peak RAM is exact on Linux and Windows. On macOS it is only sampled, so compliance stays false there.
