# Improved Blocked Attention Sparsity (CS 498 ML Systems, UIUC, Fall 2026)

Team: Haochen Ding, Lucas Cai, Yifei Li, Kevin Yang.

Text-guided BLASST for Qwen2.5-VL-7B-Instruct, written in Triton. This page covers:

1. [Reproduce the experiments](#reproduce-the-experiments): install, compile, run
2. [Configuration](#configuration): every setting we used
3. [Mid-semester snapshot](#mid-semester-snapshot-nov-3-2026): the earlier study that led here

## Reproduce the experiments

You need one NVIDIA GPU, a Linux machine and Python 3.11. We used one GH200 on NCSA
DeltaAI.

### Step 1. Get the code

```bash
git clone https://github.com/haochend413/Multimodal-BLASST.git
cd "Multimodal-BLASST/CS498_BLASST_project 2"
```

Run every command below from this folder.

### Step 2. Install

Create a Python 3.11 environment and install the versions in
[requirements.txt](requirements.txt):

```bash
module load cray-python/3.11.7    # DeltaAI only. Elsewhere, use any Python 3.11
python -m venv ~/venvs/blasst
source ~/venvs/blasst/bin/activate
python -m pip install -r requirements.txt
hf auth login    # MMBench, ScienceQA and AI2D ask for a Hugging Face token
```

In every new shell, load the module and activate the environment again. Then, on a
GPU node, check that the GPU and packages are visible:

```bash
python -c "
import torch, triton, transformers, modelopt
print('torch', torch.__version__, torch.cuda.get_device_name())
print('triton', triton.__version__, 'transformers', transformers.__version__, 'modelopt', modelopt.__version__)"
```

The environment we used:

| Component            | Version                                      |
| -------------------- | -------------------------------------------- |
| GPU                  | NVIDIA GH200 120GB (NCSA DeltaAI)            |
| OS                   | SUSE Linux Enterprise Server 15 SP7, aarch64 |
| Python               | 3.11.7                                       |
| PyTorch, torchvision | 2.14.0+cu130 (CUDA 13.0), 0.29.1             |
| Triton               | 3.8.0                                        |
| Transformers         | 4.57.6                                       |
| lmms-eval            | 0.7.4                                        |
| ModelOpt             | 0.47.0                                       |

The model and datasets download on first use.

### Step 3. Compile

There is no separate build command. Triton compiles each kernel the first time
it runs and caches the binary in `~/.triton/cache`. To compile the kernels and
check them against the PyTorch reference, run the tests on the GPU:

```bash
python -m pytest -q code/test_triton_guided.py code/test_binary_phase_controls.py
```

### Step 4. Set the shared options

All main results use the same 8 tasks, the same 25 questions per task and the
same thresholds. Set them once per shell:

```bash
OUT="$HOME/blasst-results/reproduce"
mkdir -p "$OUT"
TASKS=(MME MMMU MMBench POPE ScienceQA AI2D VizWiz OCRBench)
V2=(--comparison combined --guided-backend triton
    --guided-megakernel --guided-compact-megakernel
    --prefill-lambda 0.9 --decode-lambda 0.3
    --limit 25 --sample-seed 7 --mme-pairs 25)
```

`--sample-seed 7` picks the questions, so keep it fixed. `--seed` only changes
the random baseline's choices. If you run a task list without MME, remove
`--mme-pairs 25`, or the script stops with an error.

### Step 5. Run accuracy and sparsity (seeds 7, 8, 9)

Each run evaluates BLASST (ModelOpt's Triton kernel), version 2 and matched random:

```bash
for seed in 7 8 9; do
  python -u code/run_image_benchmarks.py "${TASKS[@]}" "${V2[@]}" --seed "$seed" --skip-torch-guided \
    --latency-tokens 2 --latency-baseline modelopt-triton \
    --output "$OUT/accuracy-seed$seed.json" 2>&1 | tee "$OUT/accuracy-seed$seed.log"
done
```

`--latency-baseline modelopt-triton` makes ModelOpt's Triton kernel the scored
BLASST baseline. Without it, the script scores our PyTorch BLASST instead. The
script accepts it only together with a timing pass, so `--latency-tokens 2` adds a
short one. Ignore those timings and use step 6 for latency.

We average accuracy over the three runs and take sparsity from seed 7.

`bash version2_exp/triton_accuracy.sh` runs the same three seeds with one command,
skips finished seeds when you rerun it, and prints the accuracy table. It writes
`seed7.json`, `seed8.json` and `seed9.json` to `~/blasst-results/version2_triton_accuracy`.

### Step 6. Run latency (seed 7)

This times version 2 against ModelOpt's Triton BLASST kernel on the same
questions. Keep the GPU free of other jobs:

```bash
python -u code/run_image_benchmarks.py "${TASKS[@]}" "${V2[@]}" --seed 7 \
  --latency-only --latency-tokens 16 --latency-baseline modelopt-triton \
  --output "$OUT/latency.json" 2>&1 | tee "$OUT/latency.log"
```

To time only the attention kernels, without the rest of the model:

```bash
bash version2_exp/kernel_speedup.sh smoke    # quick check, OCRBench with 2 prompts
bash version2_exp/kernel_speedup.sh          # the same 8 tasks and 225 prompts
```

It records the query, key and value tensors from a BLASST run, then replays them
through both kernels. It reports prefill and per-token decode GPU time, summed over
the 28 layers, and writes to `~/blasst-results/version2_kernel_speedup`.

### Step 7. Run the uniform random baseline

Add `--uniform-random` to the seed 7 accuracy command. Version 2 and matched
random run again in the same job, because uniform random needs version 2's budget:

```bash
python -u code/run_image_benchmarks.py "${TASKS[@]}" "${V2[@]}" --seed 7 --skip-torch-guided --uniform-random \
  --latency-tokens 2 --latency-baseline modelopt-triton \
  --output "$OUT/uniform.json" 2>&1 | tee "$OUT/uniform.log"
```

### Step 8. Read the results

Print the averages (needs the files from steps 5 and 6):

```bash
python - "$OUT" <<'PY'
import json, sys
from pathlib import Path
from statistics import mean, median_low

out = Path(sys.argv[1])
load = lambda name: json.loads((out / name).read_text())["benchmarks"]
runs = {seed: load(f"accuracy-seed{seed}.json") for seed in (7, 8, 9)}
for arm in ("guided", "random"):
    scores = [mean(row["arms"][arm]["percent_of_baseline"] for row in run.values()) for run in runs.values()]
    print(f"{arm}: {mean(scores):.1f}% of BLASST, by seed", [round(score, 1) for score in scores])
    counts = [row["arms"][arm]["counts"] for row in runs[7].values()]
    for key in ("triton_prefill_qk_tiles", "decode_visual_keys", "decode_visual_tiles"):
        skipped = sum(c[key + "_bypassed"] for c in counts) / sum(c[key] for c in counts)
        print(f"  {key} skipped: {skipped:.1%}")
cases = [case["results"] for row in load("latency.json").values() for case in row["latency_cases"]]
for name, key, steps in (("TTFT", "first_token_seconds", 1), ("TPOT", "decode_seconds", 15),
                         ("Full", "generation_seconds", 1)):
    blasst, ours = (1000 * median_low(case[arm][key] for case in cases) / steps for arm in ("baseline", "guided"))
    print(f"{name}: BLASST {blasst:.2f} ms, ours {ours:.2f} ms, {blasst / ours:.3f}x")
PY
```

Per-task numbers are in the same files:

| Result                         | Where in the JSON                                                                  |
| ------------------------------ | ---------------------------------------------------------------------------------- |
| Accuracy                       | `benchmarks.<task>.arms.<arm>.score` and `percent_of_baseline`                     |
| Sparsity                       | `benchmarks.<task>.arms.<arm>.counts` (`*_bypassed` divided by the matching total) |
| Latency                        | `benchmarks.<task>.latency`                                                        |
| Settings and sampled questions | `settings` and `benchmarks.<task>.sample_indices`                                  |

Our recorded runs:

| Files                                                             | Content                                                                                                                                                                                                                      |
| ----------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `version2_triton_accuracy/seed7.json`, `seed8.json`, `seed9.json` | Accuracy and sparsity, with ModelOpt's Triton BLASST as the baseline. `summary.txt` has the averages. Seed 7 is the second of two runs. The first gave version 2 89.7% and random 90.3% of BLASST, and is in the git history |
| `version2_original_setting/latency.json`, `latency-extra.json`    | Latency, seed 7. The second file has ScienceQA and VizWiz, timed in a separate session. The first also has GQA, which the pooled numbers leave out                                                                           |
| `version2_sweep/`                                                 | Threshold sweep on VizWiz-LF: 25 settings with 20 prompts each, plus (0.9, 0.9) on 200 prompts. `summary.txt` has the table                                                                                                  |
| `version2_original_setting/accuracy.json`, `version2_seeds/`      | Older accuracy runs with PyTorch BLASST as the baseline. Not used in the report                                                                                                                                              |

Expect small differences: scores changed by a few answers per task when we
repeated runs, even with the same seed.

### Threshold sweep

This runs BLASST, version 2 and matched random on VizWiz-LF at all 25 threshold
settings, then (0.9, 0.9) on 200 prompts. Rerun the same command to resume:

```bash
bash version2_exp/threshold_sweep.sh table4
```

### Optional: 30-prompt run

A separate check on a different sample. It adds memory measurements and the
long-answer task VizWiz-LF. See [version2_exp/README.md](version2_exp/README.md):

```bash
bash version2_exp/run.sh smoke    # quick check, two tasks with 4 prompts each
bash version2_exp/run.sh full     # rerun the same command to resume
```

## Configuration

### Method

| Setting            | Value                                                                                                                                                    |
| ------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Model              | `Qwen/Qwen2.5-VL-7B-Instruct`, batch size 1                                                                                                              |
| BLASST threshold λ | 0.9 prefill, 0.3 decode, the same for every arm                                                                                                          |
| Skip tile          | 128 × 128 prefill, 1 × 128 decode                                                                                                                        |
| Prefill gate       | A visual row keeps vision-to-vision attention only if a text row in any head voted for it in the previous layer. Starts at layer 1 (layers count from 0) |
| Decode gate        | Each head scores only the 128-key visual tiles linked to the text tokens it keeps. With no link history, it falls back to normal BLASST                  |
| Prefill kernel     | One launch per layer: re-order, QK, skip and softmax (`--guided-compact-megakernel`)                                                                     |
| Decode kernel      | One launch per layer: text scoring, link lookup and visual attention (`--guided-megakernel`)                                                             |
| Image size         | 4 to 1,280 visual tokens per image                                                                                                                       |
| Vision encoder     | PyTorch SDPA in every arm                                                                                                                                |
| Kernel limits      | FP16 or BF16, head size 64 or 128, at most 8,192 prompt plus output tokens                                                                               |

### Arms

| Arm in the JSON                                      | Prefill rows gated                    | Decode visual keys kept                                                     |
| ---------------------------------------------------- | ------------------------------------- | --------------------------------------------------------------------------- |
| `baseline` (BLASST, ModelOpt 0.47.0's Triton kernel) | none                                  | all                                                                         |
| `guided_torch` (PyTorch version of ours)             | chosen by text votes                  | chosen by links                                                             |
| `guided` (version 2)                                 | chosen by text votes                  | chosen by links                                                             |
| `random` (matched random)                            | random, same number per layer as ours | random, same number per head and step as ours                               |
| `uniform` (uniform random)                           | the same random rows as `random`      | random, same total per layer and step as ours, spread evenly over the heads |

- Both random arms use the version 2 kernels, including re-ordering.
- If a random arm's answer runs longer than ours, it reuses our last decode budget.
- `baseline` is the same ModelOpt kernel in the accuracy, latency and 30-prompt runs.
- `guided_torch` runs only without `--skip-torch-guided`. It is a reference, not a main result.
- There is no dense arm, so accuracy is relative to BLASST, not to full attention.

### Data and seeds

| Setting              | Main runs                                                   | Optional 30-prompt run                                   |
| -------------------- | ----------------------------------------------------------- | -------------------------------------------------------- |
| Tasks                | MME, MMMU, MMBench, POPE, ScienceQA, AI2D, VizWiz, OCRBench | MME, MMMU, MMBench, GQA, POPE, AI2D, OCRBench, VizWiz-LF |
| Questions per task   | 25 (MME: 25 pairs, 50 questions)                            | 30 (MME: 15 pairs)                                       |
| Question sampling    | `--sample-seed 7`                                           | seed 7                                                   |
| Accuracy             | average of `--seed` 7, 8 and 9                              | seed 7                                                   |
| Sparsity and latency | `--seed 7`                                                  | seed 7                                                   |

GQA is left out of the main runs because we have it for seed 7 only. In that run
version 2 got 18 of 25, matched random 19 and BLASST (PyTorch) 20.

Prompts and scoring come from lmms-eval 0.7.4, zero-shot. VizWiz-LF uses our own
runner and ROUGE-L.

### Latency protocol

| Setting        | Value                                         |
| -------------- | --------------------------------------------- |
| Output length  | exactly 16 tokens                             |
| Warm-up        | one untimed run per arm on each prompt        |
| Order          | alternates between arms from prompt to prompt |
| Reported value | median (p50) over prompts                     |
| TTFT, TPOT     | time to first token, then remaining time / 15 |
