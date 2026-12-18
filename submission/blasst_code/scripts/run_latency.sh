#!/usr/bin/env bash
# Usage: bash scripts/run_latency.sh
# Latency (Table 3 and the appendix table): ours against ModelOpt's Triton BLASST kernel
# on the same 225 prompts, 16 output tokens each. Keep the GPU free of other jobs.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
OUT="${OUT:-outputs/latency}"
mkdir -p "$OUT"
python -u code/run_image_benchmarks.py MME MMMU MMBench POPE ScienceQA AI2D VizWiz OCRBench \
  --comparison combined --guided-backend triton \
  --guided-megakernel --guided-compact-megakernel --prefill-lambda 0.9 --decode-lambda 0.3 \
  --limit 25 --sample-seed 7 --mme-pairs 25 --seed 7 \
  --latency-only --latency-tokens 16 --latency-baseline modelopt-triton \
  --output "$OUT/latency.json" 2>&1 | tee "$OUT/latency.log"
python scripts/report_tables.py --latency "$OUT/latency.json"
