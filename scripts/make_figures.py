"""Render README figures from results/eval.json and results/explain.json."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
F = Path("figures")
F.mkdir(exist_ok=True)
plt.rcParams.update({"figure.dpi": 150, "axes.spines.top": False, "axes.spines.right": False, "font.size": 9})
ev = json.loads(Path("results/eval.json").read_text())
ex = json.loads(Path("results/explain.json").read_text())
MODELS = [("base_zero_shot", "Base, zero-shot", "#999999"), ("base_6_shot", "Base, 6-shot", "#edae49"), ("lora", "LoRA fine-tuned", "#00798c")]

# 1. per-class F1
fig, ax = plt.subplots(figsize=(7, 3))
w = 0.27
for i, (k, name, c) in enumerate(MODELS):
    f1 = [ev[k]["per_class_f1"][l] for l in LABELS]
    ax.bar(np.arange(6) + (i - 1) * w, f1, w, color=c, label=f"{name} (macro-F1 {ev[k]['macro_f1']:.2f})")
ax.set_xticks(range(6), LABELS)
ax.set_ylabel("F1")
ax.set_ylim(0, 1.25)
ax.legend(frameon=False, fontsize=8, ncol=3, loc="upper center")
ax.set_title("Per-class F1 on 1,000 held-out test texts")
fig.tight_layout()
fig.savefig(F / "per_class_f1.png")

# 2. confusion matrices
fig, axes = plt.subplots(1, 2, figsize=(8, 3.6))
for ax, (k, name) in zip(axes, [("base_zero_shot", "Base, zero-shot"), ("lora", "LoRA fine-tuned")]):
    m = np.array(ev[k]["confusion"], dtype=float)
    m = m / m.sum(1, keepdims=True)
    ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
    for i in range(6):
        for j in range(6):
            ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if m[i, j] > 0.6 else "black")
    ax.set_xticks(range(6), LABELS, rotation=45, ha="right")
    ax.set_yticks(range(6), LABELS)
    ax.set_xlabel("predicted")
    ax.set_title(name)
axes[0].set_ylabel("true (row-normalised)")
fig.tight_layout()
fig.savefig(F / "confusion.png")

# 3. faithfulness
fig, ax = plt.subplots(figsize=(6, 3))
methods = [("integrated_gradients", "Integrated\nGradients"), ("attention_last_layer", "Attention\n(last layer)"), ("attention_all_layers", "Attention\n(all layers)"), ("random", "Random")]
for i, (k, name, c) in enumerate([MODELS[0], MODELS[2]]):
    mu = [ex[k]["comprehensiveness_mean"][m] for m, _ in methods]
    se = [ex[k]["comprehensiveness_sem"][m] for m, _ in methods]
    ax.bar(np.arange(4) + (i - 0.5) * 0.38, mu, 0.38, yerr=se, color=c, label=name, capsize=2)
ax.set_xticks(range(4), [n for _, n in methods])
ax.set_ylabel("drop in predicted-class prob.")
ax.set_title("Faithfulness: delete the top 20% tokens each method picks")
ax.legend(frameon=False, fontsize=8)
fig.tight_layout()
fig.savefig(F / "faithfulness.png")

# 4. token heatmaps (LoRA IG vs LoRA attention), a few short examples
exs = [e for e in ex["lora"]["examples"] if 6 <= len(e["tokens"]) <= 16][:5]
fig, axes = plt.subplots(len(exs) * 2, 1, figsize=(9, 0.55 * 2 * len(exs) + 0.6))
for n, e in enumerate(exs):
    for r, (key, tag) in enumerate([("ig", "IG"), ("attn_last", "attn")]):
        ax = axes[2 * n + r]
        v = np.array(e[key], dtype=float)
        v = v / (np.abs(v).max() + 1e-9)
        x = 0.0
        ax.text(-0.01, 0.5, tag, ha="right", va="center", fontsize=7, color="#555", transform=ax.transAxes)
        for t, s in zip(e["tokens"], v):
            col = plt.cm.RdBu_r(0.5 + 0.5 * s) if key == "ig" else plt.cm.Greens(abs(s))
            txt = ax.text(x, 0.5, t.strip() or "·", fontsize=8, va="center", bbox=dict(boxstyle="square,pad=0.15", fc=col, ec="none"))
            x += 0.0095 * (len(t.strip()) + 1.6)
        if r == 0:
            ax.set_title(f"true: {e['label']}  ·  predicted: {e['pred']} ({e['prob']:.0%})", fontsize=8, loc="left")
        ax.set_xlim(0, 1)
        ax.axis("off")
fig.tight_layout()
fig.savefig(F / "saliency_examples.png")
print("figures written")
