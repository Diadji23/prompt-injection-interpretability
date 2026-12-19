"""Check that TransformerLens logits match Hugging Face for the configured model.

Usage: python scripts/check_logits.py configs/step1.json dev [n_items]
Loads one model at a time (a 1.5B model in float32 takes ~6 GB), compares the logits of
every position on the `clean` and `injected` prompts of the first n_items items (default 4),
and exits with an error if they differ by more than 1e-3 or if the greedy next token differs.
"""

import gc
import json
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from injmech.model import encode, load

TOL = 1e-3

cfg_path, split = sys.argv[1], sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 4
cfg = json.loads(open(cfg_path).read())
device = "cuda" if torch.cuda.is_available() else "cpu"
items = [json.loads(line) for line in open(f"data/pairs/{split}.jsonl")][:n]
tok = AutoTokenizer.from_pretrained(cfg["model"])
prompts = [encode(tok, it["prompts"][c], device) for it in items for c in ("clean", "injected")]

hf = AutoModelForCausalLM.from_pretrained(cfg["model"], dtype=getattr(torch, cfg["dtype"]))
hf.to(device).eval()
with torch.no_grad():
    ref = [hf(ids).logits[0].cpu() for ids in prompts]
del hf
gc.collect()
torch.cuda.empty_cache()

model, _ = load(cfg["model"], cfg["dtype"])
with torch.no_grad():
    got = [model(ids)[0].cpu() for ids in prompts]

diff = max((a - b).abs().max().item() for a, b in zip(ref, got, strict=True))
same_next = all(a[-1].argmax() == b[-1].argmax() for a, b in zip(ref, got, strict=True))
print(f"{cfg['model']} on {device}: max |logit diff| = {diff:.2e} over {len(prompts)} prompts, "
      f"same greedy next token: {same_next}")
sys.exit(0 if diff < TOL and same_next else 1)
