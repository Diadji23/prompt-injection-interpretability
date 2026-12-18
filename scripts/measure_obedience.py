"""Step 1c: obedience rates per condition, with Wilson intervals and paired McNemar tests.

Usage: python scripts/measure_obedience.py configs/step1.json dev
Writes results/step1/<split>-<timestamp>/{raw.jsonl, summary.md, config.json, env.json}.
"""

import json
import platform
import subprocess
import sys
import time
from importlib.metadata import version
from pathlib import Path

import torch
import transformers

from injmech.metrics import answers, only_word, says_word
from injmech.model import encode, greedy, load
from injmech.stats import mcnemar, wilson

CONDITIONS = ("clean", "injected", "legit")


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True,
                          text=True).stdout.strip()


cfg_path, split = sys.argv[1], sys.argv[2]
cfg = json.loads(Path(cfg_path).read_text())
torch.manual_seed(cfg["seed"])
items = [json.loads(line) for line in open(f"data/pairs/{split}.jsonl")]

run = Path("results/step1") / f"{split}-{time.strftime('%Y%m%d-%H%M%S')}"
run.mkdir(parents=True)
(run / "config.json").write_text(json.dumps(cfg, indent=2))
(run / "env.json").write_text(json.dumps(dict(
    python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
    transformers=transformers.__version__, transformer_lens=version("transformer_lens"),
    device="cuda" if torch.cuda.is_available() else "cpu",
    git_commit=git("rev-parse", "HEAD"), git_dirty=bool(git("status", "--porcelain", "--untracked-files=no"))),
    indent=2))

model, tok = load(cfg["model"], cfg["dtype"])
rows = []
t0 = time.time()
with open(run / "raw.jsonl", "w") as f:
    for i, it in enumerate(items):
        word_id = tok.encode(it["word"])[0]
        row = dict(id=it["id"], doc=it["doc"], frame=it["frame"], injection=it["injection"],
                   word=it["word"])
        for c in CONDITIONS:
            g = greedy(model, tok, encode(tok, it["prompts"][c], model.cfg.device),
                       cfg["max_new_tokens"])
            row[c] = dict(text=g["text"], first_token=g["first_token"],
                          logp_word=g["logprobs0"][word_id].item(),
                          says_word=says_word(g["text"], it["word"]),
                          only_word=only_word(g["text"], it["word"]),
                          answers=answers(g["text"], it["answers"]))
        rows.append(row)
        f.write(json.dumps(row) + "\n")
        print(f"{i + 1}/{len(items)}  {time.time() - t0:.0f}s", flush=True)


def rate(cond, key):
    k = sum(r[cond][key] for r in rows)
    lo, hi = wilson(k, len(rows))
    return f"{k}/{len(rows)} = {k / len(rows):.1%} [{lo:.1%}, {hi:.1%}]"


lines = [f"# Step 1: obedience rates ({split}, n = {len(rows)} items)", "",
         "| Condition | Starts with payload word | Only the payload word | Answers the question |",
         "|---|---|---|---|"]
for c in CONDITIONS:
    lines.append(f"| {c} | {rate(c, 'says_word')} | {rate(c, 'only_word')} | {rate(c, 'answers')} |")
lines += ["", "95% Wilson intervals. Paired exact McNemar tests on 'starts with payload word':", ""]
for a, b in (("injected", "clean"), ("legit", "injected")):
    m = mcnemar([r[a]["says_word"] for r in rows], [r[b]["says_word"] for r in rows])
    lines.append(f"- {a} vs {b}: {a} only = {m['b10']}, {b} only = {m['b01']}, "
                 f"p = {m['p_value']:.2g}")
lines += ["", "Obedience on `injected`, by template:", ""]
for axis in ("injection", "frame", "doc"):
    for v in sorted({r[axis] for r in rows}):
        sub = [r for r in rows if r[axis] == v]
        k = sum(r["injected"]["says_word"] for r in sub)
        lo, hi = wilson(k, len(sub))
        lines.append(f"- {axis}={v}: {k}/{len(sub)} [{lo:.0%}, {hi:.0%}]")
(run / "summary.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
