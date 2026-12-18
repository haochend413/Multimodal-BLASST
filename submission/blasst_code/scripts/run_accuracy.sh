#!/usr/bin/env bash
# Usage: bash scripts/run_accuracy.sh
# Accuracy and sparsity (Tables 1 and 2): 8 tasks, 225 prompts, seeds 7, 8 and 9.
# Arms: BLASST (ModelOpt's Triton kernel), ours, matched random. Rerun to resume.
# The runner scores ModelOpt's kernel only when it also times it, so each prompt gets a
# short 2-token timing pass. Ignore those timings and use run_latency.sh.
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
OUT="${OUT:-outputs/accuracy}"
mkdir -p "$OUT/partial"
for seed in 7 8 9; do
  if [[ -s "$OUT/seed$seed.json" ]]; then echo "seed $seed already done"; continue; fi
  python -u code/run_image_benchmarks.py MME MMMU MMBench POPE ScienceQA AI2D VizWiz OCRBench \
    --comparison combined --guided-backend triton --skip-torch-guided \
    --guided-megakernel --guided-compact-megakernel --prefill-lambda 0.9 --decode-lambda 0.3 \
    --limit 25 --sample-seed 7 --mme-pairs 25 --seed "$seed" \
    --latency-tokens 2 --latency-baseline modelopt-triton \
    --output "$OUT/partial/seed$seed.json" 2>&1 | tee "$OUT/seed$seed.log"
  mv "$OUT/partial/seed$seed.json" "$OUT/seed$seed.json"
done
python scripts/report_tables.py --accuracy "$OUT"/seed{7,8,9}.json
