#!/usr/bin/env bash
# Runs inside a Hugging Face Job (GPU), from a clone of this repo checked out at a fixed commit.
# Installs the package, checks the dataset and the model, then runs the given script. New
# result files are printed to the logs as a base64 tar between two markers;
# scripts/fetch_job.sh extracts them locally.
#
# Launch (from a machine logged in with `hf auth login`), with <commit> already pushed:
#   hf jobs run --flavor t4-small --timeout 1h --detach python:3.12 bash -c \
#     "git clone -q https://github.com/Diadji23/prompt-injection-interpretability.git repo \
#      && cd repo && git checkout -q <commit> \
#      && bash scripts/hf_job.sh scripts/measure_obedience.py configs/step1.json dev"
set -euo pipefail

pip install -q -e ".[dev]"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

python scripts/build_pairs.py configs/step1.json
git diff --exit-code data/pairs  # the rebuilt dataset must match the committed one
pytest -q
python scripts/check_logits.py configs/step1.json dev

touch /tmp/start
python "$@"

echo "=== RESULTS BEGIN ==="
find results -type f -newer /tmp/start | tar czf - -T - | base64 -w0
echo
echo "=== RESULTS END ==="
