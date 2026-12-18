# Dynamic Blocked Token Sparsification via Softmax Thresholding for VLMs

Code for our CS 498 Machine Learning Systems final report (UIUC, Fall 2026).
Team: Haochen Ding, Kevin Yang, Yifei Li, Lucas Cai.

We skip attention tiles in Qwen2.5-VL-7B-Instruct before their query-key product,
using the skip decisions BLASST already makes. The kernels are written in Triton.

## What you need

| Requirement | For |
|---|---|
| Python 3.9 or newer | Step 1, on any computer |
| Linux and Python 3.11 | Steps 2 to 5 |
| One NVIDIA GPU with about 24 GB of memory and a driver for CUDA 13.0 | Steps 3 to 5 |
| Internet access | Installing packages, and downloading the model and datasets on first use |
| Free Hugging Face account | Access token for the datasets |

We ran everything on one NVIDIA GH200 120GB (NCSA DeltaAI, aarch64) with Python 3.11.7.

## Step 1. Check the recorded results (no GPU, no install)

```bash
unzip blasst_code.zip
cd blasst_code
python3 scripts/report_tables.py
```

This prints every results table in the report from the JSON files in `results/`.
**Run every command in this guide from the `blasst_code` folder.**

## Step 2. Install

On DeltaAI, first run `module load cray-python/3.11.7`. Then:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
hf auth login
```

The datasets are public, but lmms-eval asks for a Hugging Face token to load most of
them. In every new shell, load the module and activate the environment again.

Check that Python sees the GPU:

```bash
python -c "import torch, triton; print(torch.__version__, triton.__version__, torch.cuda.get_device_name())"
```

On our machine this prints `2.14.0+cu130 3.8.0 NVIDIA GH200 120GB`.

## Step 3. Compile

There is no separate build command. Triton compiles each kernel the first time it runs
and caches the binary in `~/.triton/cache`. This compiles our kernels on the GPU and
checks them against the PyTorch version:

```bash
python -m pytest -q code/test_triton_guided.py
```

## Step 4. Quick run

Four POPE questions, with accuracy, sparsity and latency. The first run downloads the
model (about 17 GB) and the dataset.

```bash
bash scripts/run_smoke.sh
```

It ends by printing Tables 1 to 3 for those four questions. That is too few questions
to compare with the report.

## Step 5. Reproduce the report

| Command | Reproduces | Output |
|---|---|---|
| `bash scripts/run_accuracy.sh` | Tables 1 and 2 | `outputs/accuracy/` |
| `bash scripts/run_latency.sh` | Table 3 and the appendix table | `outputs/latency/` |
| `bash scripts/run_sweep.sh` | Table 4 | `outputs/sweep/` |

- Each script prints its tables when it finishes. Compare them with step 1.
- If `run_accuracy.sh` or `run_sweep.sh` is interrupted, rerun it. It skips finished runs.
- Keep the GPU free of other jobs during `run_latency.sh`.
- `run_sweep.sh` runs 4 settings at once, about 17 GB of GPU memory each. On a smaller
  GPU, use `JOBS=1 bash scripts/run_sweep.sh`.
- Expect small differences. Scores changed by a few answers per task when we repeated
  runs, even with the same seed. Latency depends on the GPU, so compare speedups.

## Settings

| Setting | Value |
|---|---|
| Model | `Qwen/Qwen2.5-VL-7B-Instruct`, batch size 1 |
| Thresholds (prefill, decode) | 0.9, 0.3 for every arm. The sweep uses 0.1 to 0.9 |
| Tile | 128 x 128 in prefill, 1 x 128 in decode |
| Questions | 25 per task, MME 25 pairs (50 prompts), chosen with `--sample-seed 7` |
| Seeds | `--seed` 7, 8, 9 for accuracy, 7 for sparsity and latency. It only changes the random arm |
| Latency | 16 output tokens, one warm-up per arm and prompt, alternating order |
| Kernel limits | FP16 or BF16, at most 8,192 prompt plus output tokens |

| Arm in the report | Name in the JSON | Meaning |
|---|---|---|
| BLASST | `baseline` | NVIDIA ModelOpt 0.47.0's Triton kernel |
| Ours | `guided` (sweep: `combined_binary`) | Both gates |
| Random | `random` (sweep: `combined_binary_random`) | Our kernels, with the same number of rows and keys chosen at random |

## Files

| Path | Content |
|---|---|
| `code/triton_guided.py` | Our Triton prefill and decode kernels |
| `code/tv_guided_vv.py`, `code/decode_visual_links.py` | PyTorch version of the prefill and decode gates |
| `code/blasst_attn.py` | PyTorch BLASST and the hook into Transformers |
| `code/binary_phase_controls.py` | Random control, ModelOpt adapter and latency timing |
| `code/run_image_benchmarks.py` | Runner for the eight image tasks |
| `code/attention_study.py`, `code/prepare_vizwiz_lf_study.py` | Runner and data preparation for the sweep |
| `code/test_triton_guided.py` | Kernel tests |
| other files in `code/` | Helpers the runners import, some from earlier studies |
| `scripts/` | The commands above, and `report_tables.py` |
| `results/` | Our recorded runs. ScienceQA and VizWiz latency is in `latency-extra.json`, from a separate session. `latency.json` also has GQA, which the report leaves out |
| `third_party/` | ModelOpt 0.47.0 and lmms-eval 0.7.4 (commit c144e905), unmodified |

`requirements.txt` pins PyTorch, Triton and the other packages. pip downloads them
because they are several GB and differ by platform.

## Troubleshooting

| Problem | Fix |
|---|---|
| `a CUDA GPU is required` | Run on a GPU node and check `nvidia-smi` |
| Hugging Face says a token is missing or invalid | Run `hf auth login` |
| Out of GPU memory in the sweep | Use `JOBS=1` |
| Home folder is full | Set `HF_HOME` and `TRITON_CACHE_DIR` to a larger disk |
| pip cannot find `third_party/...` | Run pip from the `blasst_code` folder |
