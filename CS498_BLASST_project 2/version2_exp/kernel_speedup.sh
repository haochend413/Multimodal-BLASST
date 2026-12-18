#!/usr/bin/env bash
# Usage: bash version2_exp/kernel_speedup.sh [smoke]
# Times only the attention kernels: version 2 against ModelOpt's Triton BLASST, on the same
# query, key and value tensors, for prefill and decode. "smoke" runs OCRBench with 2 prompts.
set -uo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
tasks=(MME MMMU MMBench POPE ScienceQA AI2D VizWiz OCRBench) sample=(--limit 25 --mme-pairs 25) name=kernels
if [[ "${1:-}" == smoke ]]; then tasks=(OCRBench) sample=(--limit 2) name=kernels-smoke; fi
OUT="${OUT:-$HOME/blasst-results/version2_kernel_speedup}"
mkdir -p "$OUT" || exit 1

python -u code/run_image_benchmarks.py "${tasks[@]}" \
  --comparison combined --guided-backend triton --guided-megakernel --guided-compact-megakernel \
  --prefill-lambda 0.9 --decode-lambda 0.3 "${sample[@]}" --sample-seed 7 --seed 7 \
  --latency-only --latency-kernels --latency-tokens 16 --latency-baseline modelopt-triton \
  --output "$OUT/$name.json" 2>&1 | tee "$OUT/$name.log" || exit 1

python - "$OUT/$name.json" <<'PY' | tee "$OUT/$name-summary.txt"
import json, sys
from statistics import median_low

tasks = {name: [case["results"] for case in row["latency_cases"]]
         for name, row in json.load(open(sys.argv[1]))["benchmarks"].items()}
tasks["All"] = [case for cases in tasks.values() for case in cases]
print("Median GPU time of the attention kernels, summed over layers (ms)")
print(f"{'Task':<10} | {'Prefill: BLASST':>15} {'ours':>7} {'speedup':>8} | {'Decode/token: BLASST':>20} {'ours':>7} {'speedup':>8}")
for name, cases in tasks.items():
    cells = []
    for key, steps in (("first_token_seconds", 1), ("decode_seconds", 15)):
        blasst, ours = (1000 * median_low(case[arm][key] for case in cases) / steps for arm in ("baseline", "guided"))
        cells += [blasst, ours, blasst / ours]
    print("{:<10} | {:>15.3f} {:>7.3f} {:>7.3f}x | {:>20.3f} {:>7.3f} {:>7.3f}x".format(name, *cells))
late = sum(arm["unqueued_passes"] for case in tasks["All"] for arm in case.values())
print(f"Passes that may include launch overhead: {late} of {len(tasks['All']) * 2 * 16}")
PY
