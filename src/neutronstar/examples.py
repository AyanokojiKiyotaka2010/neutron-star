"""Training examples, batch order and learning rate. Plain Python, no ML libraries."""
import math
import random

IGNORE = -100


def encode(tokenizer, text):
    return list(tokenizer(text, add_special_tokens=False)["input_ids"])


def qa_example(tokenizer, template, item, max_length):
    """Loss is computed on the answer (and end token) only."""
    prompt = encode(tokenizer, template.replace("{question}", item["question"]))
    answer = encode(tokenizer, " " + item["answer"]) + [tokenizer.eos_token_id]
    if len(prompt) + len(answer) > max_length:
        return None
    return prompt + answer, [IGNORE] * len(prompt) + answer


def document_examples(tokenizer, text, max_length):
    ids = encode(tokenizer, text) + [tokenizer.eos_token_id]
    step = max(1, max_length - max_length // 8)  # small overlap keeps facts from being cut apart
    out, start = [], 0
    while True:
        chunk = ids[start:start + max_length]
        out.append((chunk, list(chunk)))
        if start + max_length >= len(ids):
            return out
        start += step


def build_examples(tokenizer, template, documents, questions, max_length, qa_repeat):
    docs = [e for d in documents for e in document_examples(tokenizer, d["text"], max_length)]
    qa = [e for q in questions if (e := qa_example(tokenizer, template, q, max_length))]
    counts = {"document_chunks": len(docs), "qa_examples": len(qa),
              "qa_skipped_too_long": len(questions) - len(qa), "qa_repeat": qa_repeat}
    return docs + qa * qa_repeat, counts


def pad(batch, pad_id):
    width = max(len(ids) for ids, _ in batch)
    return {"input_ids": [ids + [pad_id] * (width - len(ids)) for ids, _ in batch],
            "attention_mask": [[1] * len(ids) + [0] * (width - len(ids)) for ids, _ in batch],
            "labels": [labels + [IGNORE] * (width - len(labels)) for _, labels in batch]}


class Order:
    """Batch number -> example indices. Depends only on (seed, number), so resume is exact."""

    def __init__(self, size, batch_size, seed):
        if size <= 0:
            raise ValueError("no training examples")
        self.size, self.batch_size, self.seed, self.cache = size, batch_size, seed, {}

    def _epoch(self, number):
        if number not in self.cache:
            order = list(range(self.size))
            random.Random(f"{self.seed}:{number}").shuffle(order)
            self.cache = {number: order}
        return self.cache[number]

    def batch(self, number):
        start = number * self.batch_size
        return [self._epoch(p // self.size)[p % self.size] for p in range(start, start + self.batch_size)]


def learning_rate(step, total, base, warmup_fraction):
    warmup = max(1, math.ceil(total * warmup_fraction))
    if step < warmup:
        return base * (step + 1) / warmup
    return base * max(0.0, (total - step) / max(1, total - warmup))
