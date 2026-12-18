#!/usr/bin/env bash
# Usage: bash scripts/run_sweep.sh [n200]
# Runs the 5x5 lambda sweep on 20 VizWiz-LF prompts (Table 4) with our kernels and prints the table.
# The BLASST baseline is ModelOpt's Triton kernel. "n200" also runs (0.9, 0.9) on 200 prompts. Rerun the same command to resume.
# JOBS=4 settings run at once, about 17 GB of GPU memory each. Use JOBS=1 on a smaller GPU.
# OUT and MANIFEST override the output folder and question file.
set -u
extra="${1:-}"
if [[ -n "$extra" && "$extra" != n200 ]]; then
  echo "Usage: bash $0 [n200]" >&2; exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1

export OUT="${OUT:-outputs/sweep}"
export MANIFEST="${MANIFEST:-data/vizwiz-lf-600.json}"
JOBS="${JOBS:-4}"
grid=(0.1 0.3 0.5 0.7 0.9)
mkdir -p "$OUT/partial" || exit 1
if [[ ! -s "$MANIFEST" ]]; then
  python code/prepare_vizwiz_lf_study.py --data-root data/vizwiz-lf --download --output "$MANIFEST" || exit 1
fi

sweep() {  # prefill lambda, decode lambda, prompts
  local name="p$1-d$2-n$3-modelopt" start=$SECONDS
  # The runner scores ModelOpt's kernel only when it also times it. Ignore the 2-token timings.
  local baseline=(--latency-tokens 2 --latency-baseline modelopt-triton)
  if [[ -s "$OUT/$name.json" ]]; then echo "$name already done"; return 0; fi
  if python -u code/attention_study.py --benchmark vizwiz-lf --manifest "$MANIFEST" \
      --binary-mask-study --combined-only --guided-backend triton --skip-torch-guided \
      --guided-megakernel --guided-compact-megakernel --lambda "$1" --decode-lambda "$2" \
      --sample-count "$3" --sample-seed 7 --random-seed 7 --vqa-shards 1 --vqa-shard-index 0 "${baseline[@]}" \
      --output "$OUT/partial/$name.json" > "$OUT/$name.log" 2>&1 \
      && mv "$OUT/partial/$name.json" "$OUT/$name.json"; then
    echo "$name done in $((SECONDS - start)) s"
  else
    echo "$name FAILED, see $OUT/$name.log" >&2; return 1
  fi
}
export -f sweep

# Run one setting alone first, so a setup problem stops here and the kernels are compiled once.
echo "Output: $OUT"
if ! sweep 0.9 0.3 20; then tail -n 20 "$OUT/p0.9-d0.3-n20-modelopt.log" >&2; exit 1; fi
status=0
for p in "${grid[@]}"; do for d in "${grid[@]}"; do echo "$p $d 20"; done; done \
  | xargs -P "$JOBS" -L 1 bash -c 'sweep "$@"' _ || status=1
if [[ "$extra" == n200 ]]; then sweep 0.9 0.9 200 || status=1; fi

python scripts/report_tables.py --sweep "$OUT" | tee "$OUT/summary.txt"
if [[ "$status" -ne 0 ]]; then echo "Some settings failed. Rerun the same command to retry them." >&2; fi
exit "$status"
