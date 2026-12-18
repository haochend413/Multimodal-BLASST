#!/usr/bin/env bash
# Usage: bash version2_exp/threshold_sweep.sh [table4]
# Runs the 5x5 lambda sweep on 20 VizWiz-LF prompts with the version 2 kernels and prints the table.
# "table4" also runs (0.9, 0.9) on 200 prompts against ModelOpt's Triton BLASST. Rerun the same command to resume.
# JOBS=4 settings run at once. OUT and MANIFEST override the output folder and question file.
set -u
extra="${1:-}"
if [[ -n "$extra" && "$extra" != table4 ]]; then
  echo "Usage: bash $0 [table4]" >&2; exit 2
fi
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." || exit 1

export OUT="${OUT:-$HOME/blasst-results/version2_sweep}"
export MANIFEST="${MANIFEST:-$HOME/blasst-results/vizwiz-lf-600.json}"
JOBS="${JOBS:-4}"
grid=(0.1 0.3 0.5 0.7 0.9)
mkdir -p "$OUT/partial" || exit 1
if [[ ! -s "$MANIFEST" ]]; then
  python code/prepare_vizwiz_lf_study.py --data-root "$HOME/vizwiz-lf" --download --output "$MANIFEST" || exit 1
fi

sweep() {  # prefill lambda, decode lambda, prompts, optional "modelopt" baseline
  local name="p$1-d$2-n$3${4:+-$4}" start=$SECONDS baseline=()
  # The runner scores ModelOpt's kernel only when it also times it. Ignore the 2-token timings.
  if [[ -n "${4:-}" ]]; then baseline=(--latency-tokens 2 --latency-baseline modelopt-triton); fi
  if [[ -s "$OUT/$name.json" ]]; then echo "$name already done"; return 0; fi
  if python -u code/attention_study.py --benchmark vizwiz-lf --manifest "$MANIFEST" \
      --binary-mask-study --combined-only --guided-backend triton --skip-torch-guided \
      --guided-megakernel --guided-compact-megakernel --lambda "$1" --decode-lambda "$2" \
      --sample-count "$3" --sample-seed 7 --random-seed 7 --vqa-shards 1 --vqa-shard-index 0 ${baseline[@]+"${baseline[@]}"} \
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
if ! sweep 0.9 0.3 20; then tail -n 20 "$OUT/p0.9-d0.3-n20.log" >&2; exit 1; fi
status=0
for p in "${grid[@]}"; do for d in "${grid[@]}"; do echo "$p $d 20"; done; done \
  | xargs -P "$JOBS" -L 1 bash -c 'sweep "$@"' _ || status=1
if [[ "$extra" == table4 ]]; then sweep 0.9 0.9 200 modelopt || status=1; fi

python - "$OUT" "${grid[@]}" <<'PY' | tee "$OUT/summary.txt"
import json, sys
from pathlib import Path

folder, grid = Path(sys.argv[1]), sys.argv[2:]


def scores(prefill, decode, prompts):
    path = folder / f"p{prefill}-d{decode}-n{prompts}{'-modelopt' if prompts == 200 else ''}.json"
    if not path.exists():
        return None
    cases = [case["results"] for case in json.loads(path.read_text())["cases"]]
    return [sum(case[arm]["rouge_l"] for case in cases) / len(cases)
            for arm in ("baseline", "combined_binary", "combined_binary_random")]


print("ROUGE-L: guided (guided - random) [PyTorch BLASST, not for the report]. Rows: prefill lambda. Columns: decode lambda.")
print("", *(f"{d:>22}" for d in grid))
gaps = []
for p in grid:
    cells = []
    for d in grid:
        if (row := scores(p, d, 20)) is None:
            cells.append("missing")
            continue
        baseline, guided, random = row
        gaps.append(guided - random)
        cells.append(f"{guided:.2f} ({guided - random:+.2f}) [{baseline:.2f}]")
    print(p, *(f"{cell:>22}" for cell in cells))
if gaps:
    print(f"Guided beats random in {sum(gap > 0 for gap in gaps)} of {len(gaps)} settings, "
          f"mean difference {sum(gaps) / len(gaps):+.2f}")
if row := scores("0.9", "0.9", 200):
    print("200 prompts at (0.9, 0.9): ModelOpt BLASST {:.2f}, guided {:.2f}, random {:.2f}".format(*row))
PY
if [[ "$status" -ne 0 ]]; then echo "Some settings failed. Rerun the same command to retry them." >&2; fi
exit "$status"
