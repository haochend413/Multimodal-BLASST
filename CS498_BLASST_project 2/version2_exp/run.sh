#!/usr/bin/env bash
# Usage: bash version2_exp/run.sh smoke | full [BENCHMARK ...]
# LIMIT=100 (default), LIMIT=25, or LIMIT=all. RESULTS overrides the output folder.
set -u
mode="${1:-}"
case "$mode" in
  smoke|full) shift ;;
  *) echo "Usage: bash $0 smoke | full [BENCHMARK ...]" >&2; exit 2 ;;
esac
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1

LIMIT="${LIMIT:-100}"
if [[ "$mode" == smoke ]]; then
  LIMIT=4
  set -- POPE
elif [[ $# -eq 0 ]]; then
  set -- MME MMMU MMBench GQA POPE AI2D OCRBench VizWiz
fi
if [[ "$LIMIT" != all && ! "$LIMIT" =~ ^[1-9][0-9]*$ ]]; then
  echo "LIMIT must be a positive integer or all" >&2; exit 2
fi
RESULTS="${RESULTS:-$HOME/blasst-results/version2_exp}/$mode-n$LIMIT"
mkdir -p "$RESULTS" || exit 1

config=(--comparison combined --guided-backend triton --skip-torch-guided
        --guided-megakernel --guided-compact-megakernel
        --prefill-lambda 0.9 --decode-lambda 0.3 --seed 7
        --latency-tokens 16 --latency-baseline modelopt-triton)

failed=()
for name in "$@"; do
  output="$RESULTS/$name.json"
  if [[ -s "$output" ]]; then
    echo "== $name: already done ($output)"
    continue
  fi
  sample=()
  if [[ "$LIMIT" != all ]]; then
    sample=(--limit "$LIMIT" --sample-seed 7)
    # MME is scored on question pairs and needs every category represented.
    if [[ "$name" == MME ]]; then
      pairs=$(( LIMIT / 2 > 25 ? LIMIT / 2 : 25 ))
      sample+=(--mme-pairs "$pairs")
    fi
  fi
  echo "== $name: started $(date '+%F %T')"
  python -u code/run_image_benchmarks.py "$name" "${config[@]}" ${sample[@]+"${sample[@]}"} \
    --output "$output" 2>&1 | tee "$RESULTS/$name.log"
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
