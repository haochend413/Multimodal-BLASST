#!/usr/bin/env bash

case "${1:-}" in
  pilot20|full) mode=$1; shift ;;
  *) printf 'Usage: bash %s pilot20 | full [BENCHMARK ...]\n' "$0" >&2; exit 2 ;;
esac

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1
results_root="${BLASST_RESULTS_DIR:-$HOME/blasst-results}"
output_dir="$results_root/triton-vs-modelopt/accuracy-latency-skips/$mode"
mkdir -p "$output_dir" || exit 1

common=(--guided-backend triton --guided-autotune --guided-exp2
        --guided-kv-splits 4 --latency-tokens 16
        --latency-baseline modelopt-triton)
image_args=(--comparison combined --prefill-lambda 0.9 --decode-lambda 0.3)
lf_args=(--benchmark vizwiz-lf --manifest "$results_root/vizwiz-lf-600.json"
         --binary-mask-study --combined-only --lambda 0.9 --decode-lambda 0.3
         --vqa-shards 1 --vqa-shard-index 0)
image_tasks=(MME MMMU MMBench GQA POPE AI2D OCRBench)

failed=0
if [[ "$mode" == pilot20 ]]; then
  python -u code/run_image_benchmarks.py "${image_tasks[@]}" "${image_args[@]}" "${common[@]}" \
    --limit 20 --sample-seed 7 --mme-pairs 20 --output "$output_dir/image-benchmarks.json" || failed=1
  python -u code/attention_study.py "${lf_args[@]}" "${common[@]}" \
    --sample-count 20 --sample-seed 7 --output "$output_dir/VizWiz-LF.json" || failed=1
  exit "$failed"
fi

if [[ $# -eq 0 ]]; then
  set -- "${image_tasks[@]}" VizWiz-LF
fi
for benchmark in "$@"; do
  report="$output_dir/$benchmark.json"
  if [[ "$benchmark" == VizWiz-LF ]]; then
    python -u code/attention_study.py "${lf_args[@]}" "${common[@]}" --output "$report" || failed=1
  elif [[ -s "$report" ]]; then
    printf 'Already completed %s (%s)\n' "$benchmark" "$report"
  else
    python -u code/run_image_benchmarks.py "$benchmark" "${image_args[@]}" "${common[@]}" \
      --output "$report" || failed=1
  fi
done
exit "$failed"
