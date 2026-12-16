"""LoRA fine-tune Qwen2.5-0.5B-Instruct on a balanced slice of dair-ai/emotion.

    python -m lora_eval.train --out runs/lora
"""
from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM

from .common import BASE_MODEL, build_prompts, label_token_ids, load_split, load_tokenizer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=300)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="runs/lora")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train = load_split("train", per_class=args.per_class, seed=args.seed)
    tok = load_tokenizer()
    ids = torch.tensor(label_token_ids(tok))
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, dtype=torch.float32)
    cfg = LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"], task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    total = args.epochs * ((len(train) + args.batch_size - 1) // args.batch_size)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 10) * max(0.0, 1 - s / total))
    ckpt = out / "ckpt.pt"  # resumable: checkpoint every 10 steps
    log, step, t0 = [], 0, time.time()
    if ckpt.exists():
        st = torch.load(ckpt)
        model.load_state_dict(st["lora"], strict=False)
        opt.load_state_dict(st["opt"])
        sched.load_state_dict(st["sched"])
        log, step = st["log"], st["step"]
        print(f"resumed at step {step}", flush=True)
    model.train()
    skip = step
    for epoch in range(args.epochs):
        order = list(range(len(train)))
        random.Random(args.seed + epoch).shuffle(order)
        for i in range(0, len(order), args.batch_size):
            if skip > 0:
                skip -= 1
                continue
            batch = [train[j] for j in order[i : i + args.batch_size]]
            enc = tok(build_prompts([t for t, _ in batch]), return_tensors="pt", padding=True)
            y = torch.tensor([c for _, c in batch])
            logits = model(**enc).logits[:, -1, :]
            loss = torch.nn.functional.cross_entropy(logits, ids[y])  # full-vocab LM loss on the label token
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            step += 1
            if step % 10 == 0:
                acc = (logits[:, ids].argmax(-1) == y).float().mean().item()
                log.append({"step": step, "loss": loss.item(), "batch_acc": acc, "seconds": time.time() - t0})
                print(json.dumps(log[-1]), flush=True)
                lora = {k: v for k, v in model.state_dict().items() if "lora_" in k}
                torch.save({"lora": lora, "opt": opt.state_dict(), "sched": sched.state_dict(), "log": log, "step": step}, ckpt)
    model.save_pretrained(out / "adapter")
    ckpt.unlink(missing_ok=True)
    (out / "train_log.json").write_text(json.dumps({"args": vars(args), "trainable_params": sum(p.numel() for p in model.parameters() if p.requires_grad), "log": log}, indent=2))


if __name__ == "__main__":
    main()
