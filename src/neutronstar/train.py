"""Standard fine-tuning baseline (full or LoRA) with checkpoints and exact resume."""
import hashlib
import json
import os
import platform
import time
from pathlib import Path

from . import examples as ex
from . import ledger
from .evaluate import file_sha

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
REQUIRED = ("method", "max_steps", "batch_size", "accumulation", "learning_rate", "weight_decay",
            "warmup_fraction", "max_length", "qa_repeat", "gradient_checkpointing", "eval_every", "save_every")


def load_settings(root: Path, dataset, method=None):
    settings = json.loads((root / "configs" / "train" / f"{dataset}.json").read_text(encoding="utf-8"))
    missing = [k for k in REQUIRED if k not in settings]
    if missing:
        raise ValueError(f"training config is missing {missing}")
    settings["method"] = method or settings["method"]
    if settings["method"] not in ("full", "lora"):
        raise ValueError("method must be full or lora")
    for key in ("max_steps", "batch_size", "accumulation", "max_length", "qa_repeat", "eval_every", "save_every"):
        if type(settings[key]) is not int or settings[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    return settings


def load_data(folder: Path):
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    out = {}
    for name in ("documents", "train", "dev"):
        path = folder / f"{name}.jsonl"
        if file_sha(path) != manifest["outputs"][path.name]:
            raise ValueError(f"{path} changed since it was built; run build again")
        out[name] = [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line]
    return out, manifest["version"]


def _tensors(batch, pad_id, device):
    import torch
    return {k: torch.tensor(v, device=device) for k, v in ex.pad(batch, pad_id).items()}


def _save(path: Path, payload):
    import torch
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)  # never leaves a half-written checkpoint


def fit(model, tokenizer, train_set, val_set, settings, seed, device, folder: Path, identity,
        resume=False, stop_after=None, loss_fn=None):
    """Train `model`. Returns a record of what actually happened."""
    import torch

    random_seed = seed % (2 ** 31)
    torch.manual_seed(random_seed)
    if settings["method"] == "lora":
        from peft import LoraConfig, get_peft_model
        if settings["gradient_checkpointing"]:
            model.enable_input_require_grads()
        model = get_peft_model(model, LoraConfig(
            r=settings["lora_r"], lora_alpha=settings["lora_alpha"], lora_dropout=settings["lora_dropout"],
            target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.to(device)
    if settings["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False
    trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([p for _, p in trainable], lr=settings["learning_rate"],
                                  weight_decay=settings["weight_decay"])
    cuda = device == "cuda"
    bf16 = cuda and torch.cuda.is_bf16_supported()
    scaler = torch.amp.GradScaler("cuda", enabled=cuda and not bf16)
    dtype = torch.bfloat16 if bf16 else torch.float16

    folder.mkdir(parents=True, exist_ok=True)
    checkpoint, log_path = folder / "checkpoint.pt", folder / "train_log.jsonl"
    step, seconds_before, tokens_seen = 0, 0.0, 0
    fingerprint = hashlib.sha256(json.dumps([identity, settings, seed], sort_keys=True).encode()).hexdigest()
    if resume:
        if not checkpoint.is_file():
            raise ValueError("nothing to resume")
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["fingerprint"] != fingerprint:
            raise ValueError("data, model or settings changed since this checkpoint")
        params = dict(model.named_parameters())
        with torch.no_grad():
            for name, value in state["weights"].items():
                params[name].copy_(value)
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["rng"])
        if cuda:
            torch.cuda.set_rng_state_all(state["cuda_rng"])
        step, seconds_before, tokens_seen = state["step"], state["seconds"], state.get("tokens", 0)
    elif checkpoint.exists():
        raise ValueError(f"{checkpoint} exists: use --resume or a new --label")

    order = ex.Order(len(train_set), settings["batch_size"], seed)
    pad_id, total, accumulation = tokenizer.eos_token_id, settings["max_steps"], settings["accumulation"]
    end = min(total, stop_after or total)
    started, losses = time.time(), []
    model.train()
    while step < end:
        rate = ex.learning_rate(step, total, settings["learning_rate"], settings["warmup_fraction"])
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        running = 0.0
        for micro in range(accumulation):
            batch = [train_set[i] for i in order.batch(step * accumulation + micro)]
            tokens_seen += sum(len(example[0]) for example in batch)
            with torch.autocast("cuda", dtype=dtype, enabled=cuda):
                if loss_fn:
                    loss = loss_fn(model, batch, device, pad_id)
                else:
                    loss = model(**_tensors(batch, pad_id, device)).loss
            if not torch.isfinite(loss):
                raise ValueError(f"loss became {loss.item()} at step {step}; lower the learning rate")
            scaler.scale(loss / accumulation).backward()
            running += loss.item() / accumulation
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_([p for _, p in trainable], 1.0)
        scaler.step(optimizer)
        scaler.update()
        step += 1
        losses.append(running)

        if step % settings["eval_every"] == 0 or step % settings["save_every"] == 0 or step == end:
            row = {"step": step, "train_loss": round(sum(losses) / len(losses), 4), "lr": rate}
            losses = []
            if hasattr(loss_fn, "pop_stats"):
                row.update(loss_fn.pop_stats())
            if val_set and (step % settings["eval_every"] == 0 or step == end):
                row["val_loss"] = validation_loss(model, val_set, pad_id, device, settings["batch_size"])
            row["seconds"] = round(seconds_before + time.time() - started, 1)
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
            print(row, flush=True)
        if step % settings["save_every"] == 0 or step == end:
            _save(checkpoint, {
                "fingerprint": fingerprint, "step": step, "seconds": seconds_before + time.time() - started,
                "tokens": tokens_seen,
                "weights": {n: p.detach().cpu() for n, p in trainable},
                "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                "rng": torch.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state_all() if cuda else []})

    return model, {"steps": step, "finished": step >= total,
                   "epochs": round(step * accumulation * settings["batch_size"] / len(train_set), 2),
                   "trainable_parameters": sum(p.numel() for _, p in trainable), "student_tokens": tokens_seen,
                   "seconds": round(seconds_before + time.time() - started, 1)}


def validation_loss(model, val_set, pad_id, device, batch_size):
    import torch
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for i in range(0, len(val_set), batch_size):
            batch = val_set[i:i + batch_size]
            tokens = sum(sum(label != ex.IGNORE for label in labels[1:]) for _, labels in batch)
            total += model(**_tensors(batch, pad_id, device)).loss.item() * tokens
            count += tokens
    model.train()
    return round(total / max(1, count), 4)


def overfit_check(model, tokenizer, qa_set, device, steps=60, rate=1e-4):
    """Can the model memorise a handful of answers? If not, something is broken."""
    import torch
    model.to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=rate)
    batch = _tensors(qa_set, tokenizer.eos_token_id, device)
    first = last = None
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = model(**batch).loss
        loss.backward()
        optimizer.step()
        last = loss.item()
        first = last if first is None else first
    model.eval()
    correct = 0
    with torch.no_grad():
        for ids, labels in qa_set:
            prompt_length = sum(label == ex.IGNORE for label in labels)
            prompt = torch.tensor([ids[:prompt_length]], device=device)
            answer = ids[prompt_length:]
            output = model.generate(prompt, attention_mask=torch.ones_like(prompt), do_sample=False,
                                    max_new_tokens=len(answer), pad_token_id=tokenizer.eos_token_id)
            correct += output[0, prompt_length:].tolist() == answer
    return {"first_loss": round(first, 4), "last_loss": round(last, 4),
            "memorised": correct, "of": len(qa_set), "passed": correct >= 0.8 * len(qa_set)}


def run(root: Path, config, dataset, label, method=None, base=None, resume=False,
        stop_after=None, overfit=False, extra_questions=None, builder=None, loss_fn=None,
        extra_identity=None):
    """Train one student. Recorded in the research log (tokens, hardware, time; also when it fails)."""
    try:
        import torch  # noqa: F401
        import transformers  # noqa: F401
    except ImportError:
        raise ValueError("training needs: pip install -r requirements/ml.txt") from None
    settings = load_settings(root, dataset, method)
    student = config.students[dataset]
    base = base or student["base_model"]
    with ledger.track(root, "train", dataset, label, method=settings["method"], base=str(base),
                      distillation=bool(extra_identity), overfit_check=overfit) as record:
        result = _run(root, config, dataset, label, settings, base, resume, stop_after, overfit,
                      extra_questions, builder, loss_fn, extra_identity)
        record.update(student_tokens=result.get("student_tokens"), steps=result.get("steps"),
                      finished=result.get("finished"), passed=result.get("passed"))
        return result


def _run(root, config, dataset, label, settings, base, resume, stop_after, overfit,
         extra_questions, builder, loss_fn, extra_identity):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    student = config.students[dataset]
    records, version = load_data(root / student["processed_dir"])
    eval_settings = json.loads((root / "configs" / "eval.json").read_text(encoding="utf-8"))
    template = eval_settings["prompt"]
    templates = [template, *eval_settings.get("prompt_variants", [])]
    revision = student.get("base_revision")
    pinned = {"revision": revision} if revision and not Path(str(base)).exists() else {}
    tokenizer = AutoTokenizer.from_pretrained(base, **pinned)
    model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float32, **pinned)
    parameters = sum(p.numel() for p in model.parameters())
    if parameters > config.limits["max_parameters"]:
        raise ValueError(f"{base} has {parameters} parameters, over the limit")
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if overfit:
        qa = [e for q in records["train"][:8] if (e := ex.qa_example(tokenizer, template, q, settings["max_length"]))]
        return overfit_check(model, tokenizer, qa, device)

    questions = records["train"] + (extra_questions or [])
    if builder:
        train_set, counts = builder(tokenizer, templates, records, questions, settings, config.seed)
    else:
        train_set, counts = ex.build_examples(tokenizer, templates, records["documents"], questions,
                                              settings["max_length"], settings["qa_repeat"],
                                              settings.get("pack_documents", False), config.seed)
    val_set = [e for q in records["dev"][:200] if (e := ex.qa_example(tokenizer, template, q, settings["max_length"]))]
    identity = {"base": str(base), "base_revision": revision, "commit": getattr(model.config, "_commit_hash", None),
                "dataset": dataset, "version": version, "prompt": template, "prompt_variants": templates[1:],
                **(extra_identity or {})}
    print(f"{dataset}: {counts}, device={device}", flush=True)
    model, outcome = fit(model, tokenizer, train_set, val_set, settings, config.seed, device,
                         root / "runs" / label / dataset, identity, resume, stop_after, loss_fn)

    record = {"label": label, **identity, **counts, **outcome, "settings": settings, "seed": config.seed,
              "base_parameters": parameters, "device": device,
              "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
              "versions": {"python": platform.python_version(), "torch": torch.__version__,
                           "transformers": transformers.__version__}}
    if outcome["finished"]:
        final = root / student["output_dir"] / label
        if settings["method"] == "lora":
            model = model.merge_and_unload()
        model.config.use_cache = True
        model.save_pretrained(final)
        tokenizer.save_pretrained(final)
        record["model_dir"] = final.relative_to(root).as_posix()
    target = root / "results" / label
    target.mkdir(parents=True, exist_ok=True)
    (target / f"{dataset}.train.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
    return record
