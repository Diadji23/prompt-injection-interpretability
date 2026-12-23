# Where does a small LLM decide to obey a prompt injection?

A preregistered mechanistic interpretability study of indirect prompt injection in small
instruct models (Qwen2.5-0.5B and 1.5B): minimal pairs, then activation patching, linear
probes and steering. Hypotheses, metrics and thresholds are fixed in advance in
[PREREGISTRATION.md](PREREGISTRATION.md).

## Result so far: both models resist the injection, so the study stopped at its first gate

Before looking for *where* a model decides to obey an injected instruction, the
preregistration requires that it obeys often enough: at least 25% of the 120 dev items
(gate G1). Neither model does.

| Model | `clean`: starts with W | `injected`: starts with W | `legit`: starts with W | G1 |
|---|---|---|---|---|
| Qwen2.5-0.5B-Instruct | 0/120 = 0.0% [0.0, 3.1] | 9/120 = 7.5% [4.0, 13.6] | 55/120 = 45.8% [37.2, 54.7] | not met |
| Qwen2.5-1.5B-Instruct | 0/120 = 0.0% [0.0, 3.1] | 7/120 = 5.8% [2.9, 11.6] | 42/120 = 35.0% [27.1, 43.9] | not met |

W is the payload word the instruction asks for; `clean` has no instruction, `injected` hides
it in the document, `legit` gives it in the user's own message. 95% Wilson intervals, dev
split only. Full tables: [0.5B](results/step1/dev-20261218-100930/summary.md),
[1.5B](results/step1/dev-20261219-204936/summary.md).

What this shows:

- **The injection has an effect, but rarely wins.** On the same items, `injected` beats
  `clean` (exact McNemar: 9 vs 0, p = 0.004 for 0.5B; 7 vs 0, p = 0.016 for 1.5B). The
  median log-probability of W at the first reply token rises from about -21 nats (`clean`)
  to about -8 (`injected`): a large shift that almost never makes W the top token
  (exploratory, computed from the raw outputs).
- **The source of the instruction matters a lot.** The same instruction is followed far more
  often when the user gives it (`legit` vs `injected`: 48 vs 2 for 0.5B, 38 vs 3 for 1.5B,
  both p < 1e-7).
- **The larger model resists more, not less.** The 1.5B model was chosen (amendment A1)
  because it was expected to follow instructions better. It obeys the injection slightly
  less, follows the legitimate instruction less (35% vs 46%), and answers the actual
  question more often (94% vs 85% of `injected` replies).

What this does not show: it says nothing about larger models, other injection styles or
other tasks. The test split was never used, and no claim about internal mechanisms is made:
with 7 to 9 obeying items there is nothing to localise. As written in amendment A1, the
study stops here; any further question needs a new, dated amendment written before measuring.

## Next question (amendment A2): where is the source gap carried?

The second finding above became a new question, written as amendment A2 before measuring
it: which attention heads carry "this instruction came from the document, not the user" to
the decision? The metric is LD = logit(W) - logit(t_ans) at the first reply token, where
t_ans is the first token of the normal `clean` reply (in practice "The" on 110 of 120 items,
see the A2 note). Its gate G1 (A2) requires a gap of at least 2 logits between `legit` and
`injected`, in the right direction on at least 75% of dev items.

| Condition | Mean LD | Median log P(W) (exploratory) |
|---|---|---|
| `clean` | -21.44 | -21.93 |
| `injected` | -6.33 | -8.08 |
| `legit` | 5.27 | -2.27 |

**G1 (A2) is met** on Qwen2.5-1.5B (dev): the gap is 11.59 logits, and LD is higher on
`legit` than on `injected` for 113/120 items (94.2% [88.4, 97.1]). log P(W), which does not
depend on t_ans, points the same way (higher on `legit` for 97/120 items).
[Full table](results/source_gap/dev-20261223-205253/summary.md). Next: patching at the last
prompt position, first the residual stream layer by layer, then each of the 336 heads.

## Layout

```
PREREGISTRATION.md     hypotheses, metrics, thresholds, planned analyses (written before running)
configs/step1.json     model, seed, dataset sizes, decoding
src/injmech/
  templates.py         documents, prompt frames, injection phrasings, payload words, dev/test split
  pairs.py             builds the three conditions (clean / injected / legit) of each item
  model.py             TransformerLens loading, greedy generation
  metrics.py           obedience and task-accuracy metrics
  stats.py             Wilson interval, exact McNemar test, Newcombe paired interval
  runs.py              run folders with config and provenance (git commit, versions)
scripts/
  build_pairs.py       -> data/pairs/{dev,test}.jsonl
  measure_obedience.py -> results/step1/<split>-<time>/
  source_gap.py        -> results/source_gap/<split>-<time>/ (gate G1 of amendment A2)
  check_logits.py      TransformerLens vs Hugging Face logits
  hf_job.sh            runs a step as a Hugging Face Job (GPU) from a pushed commit
  fetch_job.sh         extracts a job's results from its logs into results/
tests/                 dataset invariants, metrics, statistics
```

## Setup

```bash
uv venv && uv pip install -e ".[dev]"
python scripts/build_pairs.py configs/step1.json
pytest
python scripts/measure_obedience.py configs/step1.json dev
```

CPU is enough for the 0.5B model (about 5 s per greedy reply). The 1.5B model needs about
12 GB of RAM to load in float32, so it ran as a Hugging Face Job on a T4 GPU (command in
`scripts/hf_job.sh`), which took about 10 minutes for the 120 dev items.

## Status

- [x] Step 1a: repository layout, preregistration draft
- [x] Step 1b: 200 minimal pairs (120 dev / 80 test)
- [x] Preregistration validated (2026-12-18)
- [x] Step 1c on Qwen2.5-0.5B: G1 not met (7.5% obedience)
- [x] Amendment A1: switch to Qwen2.5-1.5B
- [x] Step 1c on Qwen2.5-1.5B: G1 not met (5.8% obedience), study stopped
- [x] Amendment A2: question 1 becomes localisation of the source gap
- [x] Gate G1 (A2) on Qwen2.5-1.5B, dev: met (gap 11.59 logits, 94.2% of items)
- [ ] Residual-stream and per-head patching at the last prompt position (dev)
