"""One command that exercises the pipeline end to end on a tiny made-up sample.

Stages: environment, data, training (tiny random model, no downloads), reload and generate, and optionally a real
GGUF through the real llama-server. Each stage reports PASS, FAIL or SKIP with the reason.
Nothing here is real data or a real result; it only proves the machinery runs on this computer.
"""
import json
import shutil
import tempfile
import traceback
from pathlib import Path

from . import data, env_check, evaluate, train
from .config import load_config

PASS, FAIL, SKIP = "PASS", "FAIL", "SKIP"
FOLDER_RAW = "data/raw/fictionalqa"


def synthetic_root(project: Path, target: Path, towns=24):
    """A throw-away project folder with a tiny FictionalQA-shaped dataset."""
    shutil.copytree(project / "configs", target / "configs")
    raw = target / FOLDER_RAW
    raw.mkdir(parents=True)
    docs = [{"fiction_id": f"d{i}", "fiction": f"Town {i} opened in {2000 + i}. Its mayor is Person {i}.",
             "event_id": "e", "style": "news"} for i in range(towns)]
    qa = [{"question_id": f"q{i}", "fiction_id": f"d{i}", "question": f"When did town {i} open?",
           "natural_answer": str(2000 + i), "duplicate_root": f"q{i}"} for i in range(towns)]
    for name, rows in (("fictions", docs), ("fict_qa", qa)):
        (raw / f"{name}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    config = load_config(target)
    student = config.students["fictionalqa"]
    data.write(target / student["processed_dir"], data.build(target, "fictionalqa", student["raw_dir"], config.seed))
    return config


def tiny_model(folder: Path, texts):
    """A random 2-layer Llama and a small BPE tokenizer, built locally (no download)."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(
        vocab_size=400, special_tokens=["<|eos|>"], initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|eos|>", pad_token="<|eos|>")
    fast.save_pretrained(folder)
    model = LlamaForCausalLM(LlamaConfig(
        vocab_size=len(fast), hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
        num_key_value_heads=2, max_position_embeddings=512, eos_token_id=fast.eos_token_id,
        pad_token_id=fast.pad_token_id))
    model.save_pretrained(folder)


def _train_stage(project, work, config):
    try:
        import torch  # noqa: F401
        import tokenizers  # noqa: F401
        import transformers  # noqa: F401
    except ImportError as e:
        return SKIP, f"needs torch, transformers and tokenizers ({e.name} missing): pip install -r requirements/ml.txt"
    folder = work / "tiny-model"
    folder.mkdir()
    records, _ = train.load_data(work / config.students["fictionalqa"]["processed_dir"])
    tiny_model(folder, [d["text"] for d in records["documents"]] + [q["question"] for q in records["train"]])
    path = work / "configs" / "train" / "fictionalqa.json"
    path.write_text(json.dumps({
        "method": "full", "max_steps": 8, "batch_size": 2, "accumulation": 2, "learning_rate": 1e-3,
        "weight_decay": 0.0, "warmup_fraction": 0.1, "max_length": 96, "qa_repeat": 2, "pack_documents": True,
        "lora_r": 8, "lora_alpha": 16, "lora_dropout": 0.0, "gradient_checkpointing": False,
        "eval_every": 4, "save_every": 4}), encoding="utf-8")
    result = train.run(work, config, "fictionalqa", "smoke", base=str(folder))
    final = work / result["model_dir"]
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(final)
    tokenizer = AutoTokenizer.from_pretrained(final)
    ids = tokenizer("Question: When did town 3 open?\nAnswer:", return_tensors="pt", return_token_type_ids=False)
    out = model.generate(**ids, max_new_tokens=4, do_sample=False, pad_token_id=tokenizer.eos_token_id)
    return PASS, (f"{result['steps']} steps, {result['student_tokens']:,} tokens, loss logged, "
                  f"model saved, reloaded and generated {out.shape[1] - ids['input_ids'].shape[1]} tokens")


def _engine_stage(work, config, model, server):
    path = work / "smoke.gguf"
    shutil.copyfile(model, path)
    summary = evaluate.run(work, config, "fictionalqa", path, [server], "smoke-engine", limit=5)
    foot = summary["footprint"]
    return PASS, (f"{summary['n']} questions answered by {Path(model).name}; peak RAM "
                  f"{foot['peak_ram_bytes'] / 2 ** 20:.0f} MiB ({foot['memory_method']}); "
                  f"{summary['tokens_per_second']} tok/s; limits met: {foot['compliant']}")


def run(project: Path, model=None, server=None):
    """Returns a list of (stage, status, detail)."""
    results = []

    def stage(name, fn):
        try:
            status, detail = fn()
        except Exception as e:  # a smoke test reports problems, it does not hide them
            status, detail = FAIL, f"{type(e).__name__}: {e}"
            traceback.print_exc()
        results.append((name, status, detail))
        print(f"  {status:4} {name}: {detail}", flush=True)
        return status

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        state = {}

        def environment():
            info = env_check.collect(project)
            gpus = ", ".join(info["nvidia_gpus"]) or "no NVIDIA GPU"
            return PASS, f"python {info['python']}, {info['logical_cpus']} CPUs, {gpus}"

        def prepare():
            state["config"] = synthetic_root(project, work)
            report = json.loads((work / "data/processed/fictionalqa/report.json").read_text())
            return PASS, f"{report['documents']} documents, {report['questions_train']} train and {report['questions_dev']} dev questions"

        stage("environment", environment)
        if stage("data pipeline", prepare) != PASS:
            return results
        stage("training (tiny model)", lambda: _train_stage(project, work, state["config"]))
        if model and server:
            stage("real GGUF + llama-server", lambda: _engine_stage(work, state["config"], Path(model), server))
        else:
            results.append(("real GGUF + llama-server", SKIP, "pass --model and --server to test the real engine"))
            print(f"  SKIP real GGUF + llama-server: {results[-1][2]}")
    return results
