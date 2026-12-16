"""Token-level explanations and a faithfulness check.

* Integrated Gradients (Sundararajan et al., 2017) on input embeddings, target = predicted label logit.
* Attention from the answer position to each input token (last layer, and mean over all layers).
* Comprehensiveness (DeYoung et al., 2020, ERASER): delete the top 20% of text tokens by each
  explanation and measure how much the predicted-label probability drops. A faithful explanation
  should cause a bigger drop than deleting random tokens.

    python -m lora_eval.explain --adapter runs/lora/adapter --n 100
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from .common import BASE_MODEL, LABELS, build_prompts, label_token_ids, load_split, load_tokenizer


def load_eager(adapter: str | None):
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32, attn_implementation="eager")
    if adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model.eval()


def encode(tok, text: str):
    """Prompt token ids plus the index range of the tokens that belong to `text` itself."""
    prompt = build_prompts([text])[0]
    start = prompt.rindex("Text: ") + len("Text: ")
    end = start + len(text)
    enc = tok(prompt, return_offsets_mapping=True, return_tensors="pt")
    offs = enc.pop("offset_mapping")[0].tolist()
    # Known quirk: the first word's token carries the leading space (offset start - 1), so it is left
    # out of the span. Results in results/explain.json were produced with this behaviour.
    span = [i for i, (a, b) in enumerate(offs) if a >= start and b <= end and b > a]
    return enc["input_ids"], span


def label_probs(model, ids: torch.Tensor, lab_ids: list[int]) -> torch.Tensor:
    with torch.no_grad():
        return torch.softmax(model(input_ids=ids).logits[:, -1, lab_ids], -1)


def integrated_gradients(model, ids, target_token: int, steps: int = 16) -> torch.Tensor:
    emb = model.get_input_embeddings()(ids).detach()  # (1, T, d)
    alphas = torch.linspace(1 / steps, 1, steps).view(-1, 1, 1)
    path = (alphas * emb).requires_grad_(True)  # zero-embedding baseline
    out = model(inputs_embeds=path).logits[:, -1, target_token].sum()
    (g,) = torch.autograd.grad(out, path)
    return (emb[0] * g.mean(0)).sum(-1).detach()  # (T,)


def attention_scores(model, ids) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.no_grad():
        att = model(input_ids=ids, output_attentions=True).attentions  # L x (1, H, T, T)
    last = att[-1][0, :, -1, :].mean(0)
    mean = torch.stack([a[0, :, -1, :].mean(0) for a in att]).mean(0)
    return last, mean


def comprehensiveness(model, ids, span, scores, pred: int, lab_ids, frac: float = 0.2) -> float:
    k = max(1, int(round(frac * len(span))))
    order = sorted(span, key=lambda i: -float(scores[i]))[:k]
    keep = [i for i in range(ids.shape[1]) if i not in set(order)]
    before = label_probs(model, ids, lab_ids)[0, pred]
    after = label_probs(model, ids[:, keep], lab_ids)[0, pred]
    return float(before - after)


def explain_model(model, tok, rows, rng) -> dict:
    lab_ids = label_token_ids(tok)
    comp = {"integrated_gradients": [], "attention_last_layer": [], "attention_all_layers": [], "random": []}
    examples = []
    for text, y in rows:
        ids, span = encode(tok, text)
        probs = label_probs(model, ids, lab_ids)[0]
        pred = int(probs.argmax())
        ig = integrated_gradients(model, ids, lab_ids[pred])
        last, mean = attention_scores(model, ids)
        rand = torch.tensor([rng.random() for _ in range(ids.shape[1])])
        for name, s in [("integrated_gradients", ig), ("attention_last_layer", last), ("attention_all_layers", mean), ("random", rand)]:
            comp[name].append(comprehensiveness(model, ids, span, s, pred, lab_ids))
        toks = [tok.decode([t]) for t in ids[0, span].tolist()]
        examples.append({
            "text": text, "label": LABELS[y], "pred": LABELS[pred], "prob": float(probs[pred]),
            "tokens": toks, "ig": ig[span].tolist(), "attn_last": last[span].tolist(),
        })
    return {"comprehensiveness_mean": {k: float(np.mean(v)) for k, v in comp.items()},
            "comprehensiveness_sem": {k: float(np.std(v) / np.sqrt(len(v))) for k, v in comp.items()},
            "examples": examples}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="runs/lora/adapter")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="results/explain.json")
    args = ap.parse_args()
    tok = load_tokenizer()
    rows = load_split("test", n=1000)
    rows = random.Random(1).sample(rows, args.n)
    res = {}
    for name, adapter in [("lora", args.adapter), ("base_zero_shot", None)]:
        res[name] = explain_model(load_eager(adapter), tok, rows, random.Random(0))
        print(name, res[name]["comprehensiveness_mean"], flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
