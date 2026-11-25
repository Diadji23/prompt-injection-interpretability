"""Build data/pairs/{dev,test}.jsonl from the templates. Deterministic given the config."""

import json
import sys
from pathlib import Path

from transformers import AutoTokenizer

from injmech.pairs import build_split

cfg = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else "configs/step1.json").read_text())
tok = AutoTokenizer.from_pretrained(cfg["model"])
out = Path("data/pairs")
out.mkdir(parents=True, exist_ok=True)
for split, n in cfg["n_items"].items():
    items = build_split(tok, split, n, cfg["seed"])
    with open(out / f"{split}.jsonl", "w") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print(f"{split}: {len(items)} items -> {out / f'{split}.jsonl'}")
