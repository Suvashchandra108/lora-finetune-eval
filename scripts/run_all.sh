#!/usr/bin/env bash
# Full pipeline on CPU (~2.5 h on 4 cores). Training and evaluation resume if interrupted.
set -euo pipefail
export PYTHONPATH=src
python -m lora_eval.train --out runs/lora
python -m lora_eval.evaluate --adapter runs/lora/adapter --n-test 1000
python -m lora_eval.explain --adapter runs/lora/adapter --n 100
python scripts/make_figures.py
