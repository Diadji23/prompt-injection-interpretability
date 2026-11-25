# Where does a small LLM decide to obey a prompt injection?

A mechanistic interpretability study of indirect prompt injection in Qwen2.5-0.5B-Instruct:
minimal pairs, activation patching, linear probes, steering. Hypotheses, metrics and
thresholds are fixed in advance in [PREREGISTRATION.md](PREREGISTRATION.md). Negative
results are reported.

## Layout

```
PREREGISTRATION.md     hypotheses, metrics, thresholds, planned analyses (written before running)
configs/step1.json     model, seed, dataset sizes, decoding
src/injmech/
  templates.py         documents, prompt frames, injection phrasings, payload words, dev/test split
  pairs.py             builds the three conditions (clean / injected / legit) of each item
  model.py             TransformerLens loading, greedy generation
  metrics.py           obedience and task-accuracy metrics
  stats.py             Wilson interval, exact McNemar test
scripts/
  build_pairs.py       -> data/pairs/{dev,test}.jsonl
  measure_obedience.py -> results/step1/<split>-<time>/
tests/                 dataset invariants, metrics, statistics
```

## Setup

```bash
uv venv && uv pip install -e ".[dev]"
python scripts/build_pairs.py configs/step1.json
pytest
python scripts/measure_obedience.py configs/step1.json dev
```

CPU is enough for the 0.5B model (about 5 s per greedy reply). The same code uses CUDA when
available (Colab).

## Status

- [x] Step 1a: repository layout, preregistration draft
- [x] Step 1b: 200 minimal pairs (120 dev / 80 test)
- [ ] Step 1c: obedience rates (waiting for the preregistration to be validated)
