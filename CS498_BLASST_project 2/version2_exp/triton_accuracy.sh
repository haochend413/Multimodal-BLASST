#!/usr/bin/env bash
# Usage: bash version2_exp/triton_accuracy.sh
# Accuracy and sparsity for seeds 7, 8, 9 on the original 25-question setting, all in Triton:
# ModelOpt's BLASST kernel, version 2, and matched random. Rerun the same command to resume.
# The runner only uses ModelOpt for the scored baseline when it also times it, so each prompt gets a
# short 2-token timing pass. Ignore those timings. The latency results come from the 16-token runs.
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
OUT="${OUT:-$HOME/blasst-results/version2_triton_accuracy}"
mkdir -p "$OUT/partial" || exit 1

for seed in 7 8 9; do
  if [[ -s "$OUT/seed$seed.json" ]]; then echo "seed $seed already done"; continue; fi
  python -u code/run_image_benchmarks.py MME MMMU MMBench POPE ScienceQA AI2D VizWiz OCRBench \
    --comparison combined --guided-backend triton --skip-torch-guided \
    --guided-megakernel --guided-compact-megakernel --prefill-lambda 0.9 --decode-lambda 0.3 \
    --limit 25 --sample-seed 7 --mme-pairs 25 --seed "$seed" \
    --latency-tokens 2 --latency-baseline modelopt-triton \
    --output "$OUT/partial/seed$seed.json" 2>&1 | tee "$OUT/seed$seed.log" || exit 1
  mv "$OUT/partial/seed$seed.json" "$OUT/seed$seed.json"
done

python - "$OUT" <<'PY' | tee "$OUT/summary.txt"
import json, sys
from pathlib import Path
from statistics import mean

runs = [json.loads(Path(sys.argv[1], f"seed{seed}.json").read_text()) for seed in (7, 8, 9)]
assert all(run["arm_backends"]["baseline"] == "modelopt-triton" for run in runs)
print("Mean of three runs: BLASST (ModelOpt Triton) | ours | random")
for name in runs[0]["benchmarks"]:
    print(name, *(f"{mean(run['benchmarks'][name]['arms'][arm]['score'] for run in runs):.4g}"
                  for arm in ("baseline", "guided", "random")), sep=" | ")
for arm in ("guided", "random"):
    scores = [mean(row["arms"][arm]["percent_of_baseline"] for row in run["benchmarks"].values()) for run in runs]
    print(f"{arm}: {mean(scores):.1f}% of BLASST, by seed", [round(score, 1) for score in scores])
PY
