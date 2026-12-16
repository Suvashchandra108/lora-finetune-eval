"""CheckList-style behavioural tests (Ribeiro et al., 2020) read from behavior/cases.jsonl.

Three test types:
  MFT  minimum functionality: an obvious example must get the expected label.
  INV  invariance: a label-preserving edit (name swap, typo, punctuation) must not change the prediction.
  DIR  directional: an edit that should change the emotion (e.g. negation) must move the prediction
       away from the original label.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from .common import LABELS, build_prompts, label_logits

CASES = Path(__file__).resolve().parents[2] / "behavior" / "cases.jsonl"


def load_cases(path: Path = CASES) -> list[dict]:
    return [json.loads(l) for l in path.read_text().splitlines() if l.strip()]


def predict(model, tok, texts, shots=""):
    return [LABELS[i] for i in label_logits(model, tok, build_prompts(texts, shots)).argmax(-1).tolist()]


def judge(case: dict, pred_a: str, pred_b: str | None) -> bool:
    if case["type"] == "MFT":
        return pred_a == case["expect"]
    if case["type"] == "INV":
        return pred_a == pred_b
    if case["type"] == "DIR":
        return pred_b != case["away_from"]
    raise ValueError(case["type"])


def run_behavior(model, tok, shots: str = "", cases: list[dict] | None = None) -> dict:
    cases = cases or load_cases()
    a = predict(model, tok, [c["text"] for c in cases], shots)
    b_idx = [i for i, c in enumerate(cases) if "edited" in c]
    b_pred = predict(model, tok, [cases[i]["edited"] for i in b_idx], shots)
    b = dict(zip(b_idx, b_pred))
    rows, agg = [], defaultdict(lambda: [0, 0])
    for i, c in enumerate(cases):
        ok = judge(c, a[i], b.get(i))
        key = f"{c['type']}: {c['capability']}"
        agg[key][0] += ok
        agg[key][1] += 1
        rows.append({**c, "pred": a[i], "pred_edited": b.get(i), "pass": ok})
    summary = {k: f"{p}/{n}" for k, (p, n) in sorted(agg.items())}
    total = sum(r["pass"] for r in rows)
    summary["ALL"] = f"{total}/{len(rows)}"
    return {"summary": summary, "pass_rate": total / len(rows), "cases": rows}
