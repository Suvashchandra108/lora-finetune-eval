"""Data, prompt and scoring helpers shared by every script."""
from __future__ import annotations

import random

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]  # dair-ai/emotion label order
INSTRUCTION = (
    "Classify the emotion of the text as one of: sadness, joy, love, anger, fear, surprise.\n"
)
TEMPLATE = "{shots}Text: {text}\nEmotion:"


def load_split(split: str, n: int | None = None, per_class: int | None = None, seed: int = 0):
    from datasets import load_dataset

    ds = load_dataset("dair-ai/emotion", split=split)
    rows = [(r["text"], int(r["label"])) for r in ds]
    if per_class:
        rng = random.Random(seed)
        out = []
        for c in range(len(LABELS)):
            cls = [r for r in rows if r[1] == c]
            rng.shuffle(cls)
            out += cls[:per_class]
        rng.shuffle(out)
        return out
    return rows[:n] if n else rows


def load_tokenizer():
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def label_token_ids(tok) -> list[int]:
    ids = [tok(" " + w).input_ids for w in LABELS]
    assert all(len(i) == 1 for i in ids), "every label must be one token"
    return [i[0] for i in ids]


def load_model(adapter: str | None = None):
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval()


def few_shot_block(k_per_class: int = 1, seed: int = 0) -> str:
    shots = load_split("train", per_class=k_per_class, seed=seed + 99)
    return "".join(f"Text: {t}\nEmotion: {LABELS[y]}\n\n" for t, y in shots)


def build_prompts(texts: list[str], shots: str = "", instruction: bool = True) -> list[str]:
    head = INSTRUCTION + "\n" if instruction else ""
    return [head + TEMPLATE.format(shots=shots, text=t) for t in texts]


@torch.no_grad()
def label_logits(model, tok, prompts: list[str], batch_size: int = 32) -> torch.Tensor:
    """(n, 6) logits of the six label tokens at the answer position."""
    ids = label_token_ids(tok)
    out = []
    for i in range(0, len(prompts), batch_size):
        enc = tok(prompts[i : i + batch_size], return_tensors="pt", padding=True)
        out.append(model(**enc).logits[:, -1, ids])
    return torch.cat(out)
