#!/usr/bin/env bash
# Extracts the result files a Hugging Face Job printed (see scripts/hf_job.sh) into results/.
# Usage: bash scripts/fetch_job.sh <job_id>
set -euo pipefail
hf jobs logs "$1" | sed -n '/=== RESULTS BEGIN ===/,/=== RESULTS END ===/p' | sed '1d;$d' \
  | tr -d '\n' | base64 -d | tar xzvf -
