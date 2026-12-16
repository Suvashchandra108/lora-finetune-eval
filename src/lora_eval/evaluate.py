"""Held-out test-set evaluation: base zero-shot vs base few-shot vs LoRA.

    python -m lora_eval.evaluate --adapter runs/lora/adapter --n-test 1000
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .behavior import run_behavior
from .common import LABELS, build_prompts, few_shot_block, label_logits, load_model, load_split, load_tokenizer
from .metrics import accuracy, confusion, ece, macro_f1, per_class_f1


def score(model, tok, rows, shots: str = "") -> dict:
    logits = label_logits(model, tok, build_prompts([t for t, _ in rows], shots))
    probs = torch.softmax(logits, -1).numpy()
    y = np.array([c for _, c in rows])
    p = probs.argmax(1)
    return {
        "accuracy": accuracy(y, p),
        "macro_f1": macro_f1(y, p, len(LABELS)),
        "per_class_f1": dict(zip(LABELS, per_class_f1(y, p, len(LABELS)))),
        "ece": ece(probs, y),
        "confusion": confusion(y, p, len(LABELS)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="runs/lora/adapter")
    ap.add_argument("--n-test", type=int, default=1000)
    ap.add_argument("--out", default="results/eval.json")
    args = ap.parse_args()
    tok = load_tokenizer()
    test = load_split("test", n=args.n_test)
    part = Path(args.out).with_suffix(".partial.json")  # resumable per model
    done = json.loads(part.read_text()) if part.exists() else {}
    res = {"n_test": len(test), "test_label_counts": {LABELS[c]: sum(1 for _, y in test if y == c) for c in range(len(LABELS))}}
    base = load_model()
    shots = few_shot_block()
    res["few_shot_prompt"] = shots
    for name, model, s in [("base_zero_shot", base, ""), ("base_6_shot", base, shots)]:
        if name in done:
            res[name] = done[name]
            continue
        res[name] = score(model, tok, test, s)
        res[name]["behavior"] = run_behavior(model, tok, s)
        done[name] = res[name]
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        part.write_text(json.dumps(done))
        print(name, {k: v for k, v in res[name].items() if k in ("accuracy", "macro_f1", "ece")}, res[name]["behavior"]["summary"], flush=True)
    del base
    lora = load_model(args.adapter)
    res["lora"] = score(lora, tok, test)
    res["lora"]["behavior"] = run_behavior(lora, tok)
    print("lora", {k: v for k, v in res["lora"].items() if k in ("accuracy", "macro_f1", "ece")}, res["lora"]["behavior"]["summary"], flush=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
