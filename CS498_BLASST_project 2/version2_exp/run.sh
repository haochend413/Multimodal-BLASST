#!/usr/bin/env bash
# Usage: bash version2_exp/run.sh smoke | full [BENCHMARK ...]
# LIMIT=30 (default), another count, or LIMIT=all. RESULTS overrides the output folder.
# MANIFEST overrides the VizWiz-LF question file, which is prepared if missing.
set -u
mode="${1:-}"
case "$mode" in
  smoke|full) shift ;;
  *) echo "Usage: bash $0 smoke | full [BENCHMARK ...]" >&2; exit 2 ;;
esac
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1

LIMIT="${LIMIT:-30}"
MANIFEST="${MANIFEST:-$HOME/blasst-results/vizwiz-lf-600.json}"
if [[ "$mode" == smoke ]]; then
  LIMIT=4
  set -- POPE VizWiz-LF
elif [[ $# -eq 0 ]]; then
  set -- MME MMMU MMBench GQA POPE AI2D OCRBench VizWiz-LF
fi
if [[ "$LIMIT" != all && ! "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then
  echo "LIMIT must be a positive integer or all" >&2; exit 2
fi
RESULTS="${RESULTS:-$HOME/blasst-results/version2_exp}/$mode-n$LIMIT"
mkdir -p "$RESULTS" || exit 1

common=(--guided-backend triton --skip-torch-guided
        --guided-megakernel --guided-compact-megakernel --decode-lambda 0.3
        --latency-tokens 16 --latency-baseline modelopt-triton)
image=(--comparison combined --prefill-lambda 0.9 --seed 7)
long_form=(--benchmark vizwiz-lf --manifest "$MANIFEST" --binary-mask-study --combined-only
           --lambda 0.9 --random-seed 7 --sample-seed 7 --vqa-shards 1 --vqa-shard-index 0)

run_benchmark() {
  local name="$1" output="$2" sample=()
  if [[ "$name" == VizWiz-LF ]]; then
    if [[ ! -s "$MANIFEST" ]]; then
      python code/prepare_vizwiz_lf_study.py --data-root "$HOME/vizwiz-lf" --download --output "$MANIFEST" || return 1
    fi
    if [[ "$LIMIT" != all ]]; then sample=(--sample-count "$LIMIT"); fi
    # This runner checkpoints as it goes, so move the report only once it is complete.
    local partial="$RESULTS/partial/$name.json"
    mkdir -p "$RESULTS/partial"
    python -u code/attention_study.py "${long_form[@]}" "${common[@]}" ${sample[@]+"${sample[@]}"} \
      --output "$partial" && mv "$partial" "$output"
    return
  fi
  if [[ "$LIMIT" != all ]]; then
    sample=(--limit "$LIMIT" --sample-seed 7)
    # MME is scored on question pairs and needs one from each of its 14 categories.
    if [[ "$name" == MME ]]; then
      local pairs=$(( (LIMIT + 1) / 2 ))
      sample+=(--mme-pairs "$(( pairs > 14 ? pairs : 14 ))")
    fi
  fi
  python -u code/run_image_benchmarks.py "$name" "${image[@]}" "${common[@]}" ${sample[@]+"${sample[@]}"} \
    --output "$output"
}

failed=()
for name in "$@"; do
  output="$RESULTS/$name.json"
  if [[ -s "$output" ]]; then
    echo "== $name: already done ($output)"
    continue
  fi
  echo "== $name: started $(date '+%F %T')"
  run_benchmark "$name" "$output" 2>&1 | tee -a "$RESULTS/$name.log"
  if [[ "${PIPESTATUS[0]}" -ne 0 ]]; then failed+=("$name"); fi
  echo "== $name: finished $(date '+%F %T')"
done

if compgen -G "$RESULTS/*.json" > /dev/null; then
  python version2_exp/summarize.py "$RESULTS"
fi
if [[ ${#failed[@]} -gt 0 ]]; then
  echo "FAILED: ${failed[*]}. See the .log files in $RESULTS, then rerun the same command." >&2
  exit 1
fi
