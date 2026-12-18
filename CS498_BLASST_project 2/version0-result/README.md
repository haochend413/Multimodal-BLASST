# Version 0 experiment

Guided BLASST with fused kernels but no row re-ordering ("version 0") against
original BLASST in NVIDIA ModelOpt's Triton kernel, on eight image benchmarks.
The prompts, settings, and decode kernel are the same as in `version2_exp`.
Only the prefill kernel differs.

| File | Purpose |
|---|---|
| `run.sh` | Runs each benchmark in its own process and skips finished ones |
| `summarize.py` | Turns the JSON reports into `summary.md` |

## 1. Configuration

### Method

| Setting | Value |
|---|---|
| Model | Qwen/Qwen2.5-VL-7B-Instruct, batch size 1 |
| Prefill kernel | one launch per layer: QK + skip + softmax, rows in their original order (`_prefill`, the default) |
| Decode kernel | one launch per layer: text scoring + link lookup + visual attention (`--guided-megakernel`) |
| Layer 0 prefill | same kernel with nothing gated, since there are no votes yet |
| Prefill lambda / decode lambda | 0.9 / 0.3, for every arm |
| Gate start layer | 1 |
| Skip tile | 128 x 128 prefill, 1 x 128 decode |
| Image size | 4 to 1,280 visual tokens per image |
| Autotune, exp2, KV splits | off |
| Vision encoder | PyTorch SDPA in every arm |
| Length limit | 8,192 prompt plus output tokens |

### Arms

| Arm | What it is |
|---|---|
| `baseline` | Original BLASST, ModelOpt 0.47.0 Triton kernel. Used for accuracy and latency |
| `guided` | Version 0 |
| `random` | Version 0 kernels with random choices at the same budget: same number of gated visual rows per layer, same number of visual keys per head and shared decode step |

The random arm is used for accuracy and sparsity. It is not timed.

### Benchmarks

| Name | lmms-eval task | Score |
|---|---|---|
| MME | `mme` | perception + cognition |
| MMMU | `mmmu_val` | accuracy |
| MMBench | `mmbench_en_dev_static` | `gpt_eval_score` |
| GQA | `gqa` | exact match |
| POPE | `pope` | accuracy |
| AI2D | `ai2d` | exact match (flexible extract) |
| OCRBench | `ocrbench` | accuracy over the sampled questions |
| VizWiz-LF | none, uses `code/attention_study.py` | ROUGE-L F1 against the expert answer |

The first seven run through `code/run_image_benchmarks.py`. VizWiz-LF asks for
long answers, up to 128 tokens, and has its own runner with the same kernels.

By default each task uses 30 random examples (seed 7), 240 prompts in total.
MME uses 15 complete question pairs, which is also 30 prompts.

### Measurements

| Metric | Definition |
|---|---|
| Prefill rows gated | visual query rows with no vote / visual rows after layer 0 |
| V→V pairs masked | causal vision-to-vision pairs removed / all of them |
| Prefill QK tiles skipped | 128 x 128 tile products never computed / all causal tiles |
| Decode keys, tiles skipped | visible visual keys, or visual key tiles, never scored |
| TTFT | start of `generate` to the start of the second model forward |
| TPOT | remaining time / 15 |
| Full | total time for exactly 16 output tokens |
| Throughput | prompt tokens / TTFT, decode tokens / decode time, output tokens / total time |
| Peak memory | PyTorch allocator peak during the timed run, with and without what was already allocated (mostly weights) |
| Accuracy | task score, and percent of `baseline` |

Sparsity counts work skipped before QK. BLASST's own skips after QK are not
counted. Throughput is in tokens per second, not FLOPs.

Timing uses a synchronized GPU clock. On each prompt, both arms run once as a
warm-up and once timed, and the arm order alternates. Medians are nearest-rank p50.

## 2. Setup

You need one CUDA GPU and Python 3.12 with a CUDA build of PyTorch. The earlier
runs used a GH200 with PyTorch 2.11. Run everything from `CS498_BLASST_project 2`.

```bash
python -m pip install \
  "lmms-eval @ git+https://github.com/EvolvingLMMs-Lab/lmms-eval.git@c144e905aede8153ba4e8cdf6930b66fd775e781" \
  "transformers==4.57.6" "filelock==3.32.4" "triton==3.8.0" "nvidia-modelopt[hf]==0.47.0" pytest
hf auth login    # MMBench and AI2D ask for a Hugging Face token
```

VizWiz-LF needs a question file and its images. `run.sh` downloads them on first
use. To do it ahead of time:

```bash
python code/prepare_vizwiz_lf_study.py --data-root "$HOME/vizwiz-lf" --download \
  --output "$HOME/blasst-results/vizwiz-lf-600.json"
```

Check the environment:

```bash
python -c "
import torch, triton, transformers, modelopt, lmms_eval
print(torch.__version__, torch.cuda.get_device_name())
print('triton', triton.__version__, 'transformers', transformers.__version__, 'modelopt', modelopt.__version__)"
```

## 3. Compile

There is no separate build step. Triton compiles each kernel the first time it
launches and caches the binary in `~/.triton/cache` (change it with
`TRITON_CACHE_DIR`). Compilation happens in the warm-up, outside the timed run.

This compiles the kernels on the GPU and checks them against the references:

```bash
python -m pytest -q code/test_triton_guided.py
```

## 4. Run

```bash
bash version0-result/run.sh smoke          # 4 prompts each from POPE and VizWiz-LF
bash version0-result/run.sh full           # all eight benchmarks, 30 examples each
```

Other ways to run it:

```bash
bash version0-result/run.sh full MME POPE      # only some benchmarks
LIMIT=100 bash version0-result/run.sh full     # larger sample
LIMIT=all bash version0-result/run.sh full     # complete splits, many GPU-hours
```

If a benchmark fails, the others still run. Rerun the same command to retry
only the unfinished ones. To redo a finished one, delete its JSON first.
Keep the GPU free of other jobs, since they distort the timings.

## 5. Results

Reports go to `~/blasst-results/version0-result/full-n30/`: one JSON and one log
per benchmark, plus `summary.md`. Set `RESULTS=/absolute/path` to change the
parent folder. To rebuild the tables:

```bash
python version0-result/summarize.py ~/blasst-results/version0-result/full-n30
```

## 6. Reading the results

- Compare speedups within this run. Absolute times drift between sessions.
- With 30 examples, one answer is worth 3.3 points on most tasks, so small
  accuracy differences are noise.
- Without re-ordering, a prefill tile is skipped only when all of its rows are
  gated for those keys. Expect far fewer skipped tiles than version 2, even
  though a similar share of rows is gated.
- To compare with version 2, compare each run's speedup over BLASST, not
  milliseconds. Run both in the same session if you can.
- A prompt above the 8,192-token limit stops that benchmark. MMMU is the likely
  case because its questions can have several images.
