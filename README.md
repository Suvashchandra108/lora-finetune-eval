# lora-finetune-eval

**LoRA fine-tune a small instruction model for emotion classification, then evaluate it beyond accuracy: calibration, behavioural tests and token-level explanations checked for faithfulness.**

[Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) on [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion) (6 classes: sadness, joy, love, anger, fear, surprise), trained and evaluated on a 4-core CPU.

| Model (1,000 held-out test texts) | Accuracy | Macro-F1 | Calibration error (ECE ↓) | Behavioural tests |
|---|---|---|---|---|
| Base, zero-shot | 33.6% | 0.30 | 0.209 | 28 / 34 |
| Base, 6-shot (one example per class) | 52.6% | 0.43 | 0.107 | **33 / 34** |
| **LoRA fine-tuned** (1.1M trainable params, 0.22%) | **77.2%** | **0.72** | **0.028** | 30 / 34 |

LoRA more than doubles the zero-shot accuracy and gives well-calibrated probabilities. **But it does worse than the 6-shot base model on hand-written behavioural tests**: it fails half the negation tests ("i do not feel happy about the new job at all" → still *joy*). That headline is the reason this repo exists: a benchmark score alone would have hidden it.

![f1](figures/per_class_f1.png)

## 1. Fine-tuning

* **Prompt.** An instruction listing the six labels, then `Text: {text}\nEmotion:`. Each label is a single token, so classification is an argmax over six logits, and the training loss is ordinary next-token cross-entropy on that one token.
* **Data.** A balanced 1,800-example slice of the training split (300 per class; the full split is heavily skewed toward joy and sadness).
* **LoRA.** Rank 8, α 16, dropout 0.05 on `q/k/v/o_proj`; AdamW, lr 2e-4 with warm-up and linear decay, batch 16, 2 epochs (225 steps, about 37 min on CPU). Training checkpoints every 10 steps and resumes if interrupted.

## 2. Evaluation suite

**Held-out metrics** on the first 1,000 test texts (sadness 295, joy 337, love 83, anger 140, fear 115, surprise 30): accuracy, macro-F1 (because the classes are imbalanced), per-class F1, confusion matrix, and expected calibration error ([Guo et al., 2017](https://arxiv.org/abs/1706.04599)) over the softmax of the six label logits.

![confusion](figures/confusion.png)

LoRA's most common error is calling *joy* texts *love* (44 of 337), followed by *sadness* confused with *fear* or *anger*. These are neighbouring emotions whose texts share vocabulary ("i feel so loved and happy").

**Behavioural tests** ([CheckList, Ribeiro et al., 2020](https://arxiv.org/abs/2005.04118)), 34 hand-written cases in [`behavior/cases.jsonl`](behavior/cases.jsonl):

| Test | What it checks | Zero-shot | 6-shot | LoRA |
|---|---|---|---|---|
| MFT: obvious examples (3 per class) | clear-cut text gets the right label | 16 / 18 | 17 / 18 | **18 / 18** |
| INV: name / location swap | "maria" → "rahul" must not change the label | 3 / 4 | 4 / 4 | 4 / 4 |
| INV: typos | "grateful" → "greatful" must not change the label | 0 / 2 | 2 / 2 | 1 / 2 |
| INV: punctuation, neutral prefix | "!!!" or "to be honest" must not change the label | 4 / 4 | 4 / 4 | 4 / 4 |
| DIR: negation | "i do not feel happy ..." must move away from *joy* | 5 / 6 | **6 / 6** | 3 / 6 |

**Why does fine-tuning hurt negation?** The training data teaches it. dair-ai/emotion was labelled from emotion keywords, so negated sentences keep the keyword's label: the very first training example is *"i didnt feel humiliated"* → **sadness**. LoRA learned that shortcut faithfully. The 6-shot base model, which never saw those labels, reads negation correctly. Fixing this would need relabelled or counterfactual negation examples in training, not more of the same data.

## 3. Explanations, and are they faithful?

For 100 random test texts, each method scores every input token:

* **Integrated Gradients** ([Sundararajan et al., 2017](https://arxiv.org/abs/1703.01365)) on the input embeddings, toward the predicted label's logit (zero-embedding baseline, 16 steps).
* **Attention** from the answer position to each token, averaged over heads, for the last layer and for the mean over all 24 layers.

Red/blue is IG (supports / opposes the prediction), green is last-layer attention:

![saliency](figures/saliency_examples.png)

A heatmap that looks sensible is not proof. So each method is scored with **comprehensiveness** ([DeYoung et al., 2020, ERASER](https://arxiv.org/abs/1911.03429)): delete the top 20% of tokens it ranks highest and measure how much the predicted class's probability drops. Bigger drop = the method found tokens the model actually relies on.

| Probability drop after deleting the top 20% tokens | IG | Attention, last layer | Attention, all layers | Random tokens |
|---|---|---|---|---|
| LoRA model | 0.44 ± 0.04 | 0.51 ± 0.03 | **0.54 ± 0.03** | 0.12 ± 0.03 |
| Base model, zero-shot | 0.20 ± 0.02 | 0.22 ± 0.02 | 0.22 ± 0.02 | 0.07 ± 0.02 |

(mean ± standard error, n = 100)

![faithfulness](figures/faithfulness.png)

What this shows:

1. **All three methods are far better than random** (about 4× the drop), so the highlighted words really drive the prediction.
2. **Attention did slightly better than IG here**, which runs against the common "attention is not explanation" intuition ([Jain & Wallace, 2019](https://arxiv.org/abs/1902.10186)). A likely reason: for short emotion texts the decision rests on one or two keywords, and attention at the answer position finds them directly, while IG with a zero baseline also credits function words. With n = 100 the IG–attention gap is about 2 standard errors, so I would not generalise from it.
3. **After fine-tuning, every method's drop roughly doubles.** The LoRA model concentrates its decision on fewer, more decisive words (*pissed*, *honored*, *stupid*), which matches its better accuracy and its keyword-driven negation failures.

## Limitations

* 1,000 test texts and 100 explained texts, one seed. Macro-F1 on the 30 *surprise* examples is noisy.
* Published full fine-tunes on all 16k training texts reach about 93% accuracy; this is a 1,800-example, 2-epoch LoRA run sized for CPU.
* Comprehensiveness measures one notion of faithfulness; deleting tokens also creates out-of-distribution inputs.
* The explanation span leaves out each text's first word (its token carries the leading space, see `explain.encode`).
* The behavioural suite is small (34 cases) and hand-written; it is meant to surface failure types, not to be a benchmark.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
bash scripts/run_all.sh          # train, evaluate, explain, draw figures (~2.5 h on CPU)
PYTHONPATH=src pytest -q tests   # metric and test-suite unit tests (no model download)
```

| Output | Contents |
|---|---|
| `results/eval.json` | metrics, confusion matrices, calibration and every behavioural case with predictions, for all three models |
| `results/explain.json` | per-example token scores and comprehensiveness for each method |

## Code map

```
src/lora_eval/
  common.py    data, prompt, label-token scoring
  train.py     LoRA fine-tuning (resumable)
  metrics.py   accuracy, macro-F1, confusion, ECE (pure numpy, unit-tested)
  behavior.py  CheckList-style MFT / INV / DIR runner
  evaluate.py  zero-shot vs 6-shot vs LoRA comparison
  explain.py   Integrated Gradients, attention, comprehensiveness
behavior/cases.jsonl
scripts/make_figures.py
```

## References

* Hu et al. *LoRA: Low-Rank Adaptation of Large Language Models.* 2021.
* Saravia et al. *CARER: Contextualized Affect Representations for Emotion Recognition.* EMNLP 2018 (the dataset).
* Ribeiro et al. *Beyond Accuracy: Behavioral Testing of NLP Models with CheckList.* ACL 2020.
* Guo et al. *On Calibration of Modern Neural Networks.* ICML 2017.
* Sundararajan, Taly, Yan. *Axiomatic Attribution for Deep Networks.* ICML 2017.
* DeYoung et al. *ERASER: A Benchmark to Evaluate Rationalized NLP Models.* ACL 2020.
* Jain & Wallace. *Attention is not Explanation.* NAACL 2019.

MIT licensed.
