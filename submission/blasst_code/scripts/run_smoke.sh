#!/usr/bin/env bash
# Usage: bash scripts/run_smoke.sh
# Quick end-to-end check: 4 POPE questions, accuracy and latency. Writes outputs/smoke/.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
OUT="${OUT:-outputs/smoke}"
mkdir -p "$OUT"
python -u code/run_image_benchmarks.py POPE \
  --comparison combined --guided-backend triton --skip-torch-guided \
  --guided-megakernel --guided-compact-megakernel --prefill-lambda 0.9 --decode-lambda 0.3 \
  --limit 4 --sample-seed 7 --seed 7 \
  --latency-tokens 16 --latency-baseline modelopt-triton \
  --output "$OUT/smoke.json" 2>&1 | tee "$OUT/smoke.log"
python scripts/report_tables.py --accuracy "$OUT/smoke.json" --latency "$OUT/smoke.json"
