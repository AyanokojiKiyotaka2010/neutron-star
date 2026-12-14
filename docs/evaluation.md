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

Repeat for `repliqa` and `genesis`. On Windows the programs are in `build\bin\Release\` and end in `.exe`.
Use the same `--limit`, settings and data version for every model you compare. Drop `--limit` for final numbers.

## Scoring rules

- UNKNOWN: correct only if the model abstains.
- Dates and numbers: parsed values must match; extra conflicting values fail.
- Text: exact or contained answer, else token overlap of 0.8 or more. This is not semantic judging.
- Uncertain cases are flagged `needs_review` in `runs/<label>/<dataset>/predictions.jsonl`.
  Record your decisions in `results/reviews/<dataset>-<label>.json` as `{"question_id": true}` and rerun.

## Outputs

`results/<label>/<dataset>.json` (commit this: scores, versions, checksums, speed, limits) and
`runs/.../predictions.jsonl` (local only). `compliant` is true only if parameters, file size and measured
peak RAM all pass.
Peak RAM is exact on Linux and Windows. On macOS it is only sampled, so compliance stays false there.
