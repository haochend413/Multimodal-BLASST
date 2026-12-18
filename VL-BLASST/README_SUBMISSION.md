# VL-BLASST code submission and experiment README

> The code must be submitted as a self-contained ZIP file that includes all dependencies. Each code archive must include a README with a step-by-step guide explaining how to compile and run the code.

This README documents the planned all-Triton language-attention experiment and the commands supported by the current source. Copy this file to the root of the submission archive as `README.md`. Complete the remaining experimental entry points and the offline packaging verification before submitting the archive.

## 1. Algorithm and experimental variants

The project studies Qwen2.5-VL-7B-Instruct. The language decoder uses causal attention over text and visual positions. The model, tokenizer, vision encoder, prompt construction, projections, residual blocks and MLPs are shared across experiments.

All reported language-attention variants must use Triton. PyTorch supplies model execution and tensor storage. The existing benchmark harness uses the model's shared SDPA vision encoder, so the reported decoder comparison applies to language attention.

### 1.1 BLASST and the dense reference

For query position $i$ and key tile $j$, let $m_{ij}$ be the running maximum of the valid scaled attention scores through tile $j$. Let $\widetilde{m}_{ij}$ be the maximum within that tile.

BLASST skips the softmax update and PV for a key tile when every valid query row satisfies

$$
\widetilde{m}_{ij}-m_{ij}<\log\lambda.
$$

The QK product has already been computed. The dense reference disables this threshold in the ModelOpt Triton kernel. The reference still uses the same causal attention and KV cache.

### 1.2 Existing guided visual-row gate

In each prefill layer, a text-to-vision score passes the vote test when its difference from the text query's running maximum is at least `log(prefill_lambda)`. A visual key position receives one keep vote if any text query and head passes that test for the position.

Layer 0 is ungated. In layer ℓ + 1, a visual query that received no vote in layer ℓ skips its vision-to-vision interactions. Its vision-to-text interactions remain eligible. A complete query-key product is bypassed only when its eligible query rows are all gated and its key tile is entirely visual.

### 1.3 New whole visual-query tile gate

Partition the prompt into physical 128-token query and key tiles. For a visual key tile, an observation is one attention head and text-containing query tile with at least one visible text-to-vision pair. The observation votes when at least one such pair passes the prefill BLASST cutoff.

The tile vote fraction is the number of voting observations divided by the number of eligible observations. Layer 0 executes all queries. Starting at layer 1, a tile's visual queries are inactive when the tile received zero votes in the previous layer, so the cutoff rejected it for every text query tile in every head (`--prefill-tile-gate`). As an ablation, `--prefill-tile-vote-fraction` also deactivates tiles whose vote fraction falls below a supplied threshold. Tiles with no eligible observations stay active.

- An inactive pure-visual query tile bypasses the entire attention loop before Q, K and V loads. Both V→V and V→T attention contribute zero to the output.
- When visual queries are dropped from a mixed tile, it computes attention for its remaining text queries. If these fit into 64 rows, the kernel uses a half-height QK/PV block. Otherwise the text queries occupy a padded 128-row block.
- Active tiles stream through causal key tiles and apply ordinary BLASST skip-softmax.

The visual positions remain in the KV cache, and new votes can reactivate them at a later layer. QKV projections and the residual and MLP paths still run for all tokens. For the Qwen language attention used here, the output projection is bias-free, so a zero attention output produces a zero residual attention update.

### 1.4 Guided decode

Decode first scores visible text keys in the prompt and generated history. It applies the decode BLASST cutoff to text-only key tiles and unions the corresponding stored visual tile links.

The tile method stores a packed visual-tile bitset and a visibility flag per layer, head and text-query tile. It can consult individual positions if only part of a text tile is visible. The current query is excluded from its own lookup.

The decode attention kernel bypasses unselected visual key tiles before loading K and computing QK. Selected visual keys and retained text keys share one softmax. Head-level fallback computes all visible visual candidates when no selected text position has visual history. An observed empty union selects zero visual tiles. Decode records its visual decisions for later generated queries, and the full KV cache remains available.

### 1.5 Experiment arms

| Label | Prefill | Decode | Backend |
| --- | --- | --- | --- |
| Dense | Full causal attention | Full cached attention | ModelOpt Triton, skip threshold disabled |
| ModelOpt BLASST | Original BLASST | Original BLASST | ModelOpt Triton |
| VL-BLASST unguided | Original BLASST | Original BLASST | In-house Triton |
| Guided row | Previous-layer visual-row V→V gate + BLASST | Text-guided visual-key selection | In-house Triton |
| Guided tile | Previous-layer whole visual-query tile gate + BLASST | Tile-history visual-key selection | In-house Triton |
| Random tile | Matched visual query tile groups | Matched visual-key budget | In-house Triton |

The ModelOpt BLASST arm is the primary sparse baseline. The dense arm is the no-skipping accuracy reference. The in-house unguided arm controls for differences between kernel implementations. The existing combined tile experiment supports ModelOpt BLASST, Guided row, Guided tile and Random tile. Dense and in-house unguided standalone arms require further integration.

## 2. Experimental protocol

Use one NVIDIA GH200, batch size 1, the same model checkpoint and precision, the same processed inputs, and zero-shot greedy generation. Record the GPU, CUDA driver/runtime, Python, PyTorch, Transformers, Triton, ModelOpt and lmms-eval versions, as well as prompt lengths, visual-token counts and sample IDs.

Start all guided runs at layer 1. Use 128×128 prefill geometry and 128-token decode key tiles. Start the principal study with prefill λ = 0.9, decode λ = 0.3 and the zero-vote tile gate. Use the prior setting (0.9, 0.1) as a second operating point.

### 2.1 Sparsity

Use an audited run separate from latency measurements. Pool raw counts over prompts, layers and heads.

Report these metrics.

- Prefill pure-visual query tiles skipped / total pure-visual query tiles (also report the gateable denominator excluding layer 0), complete QK products bypassed / dense QK products, and half-height QK products.
- Causal V→V and V→T pairs skipped, with each region's own denominator.
- Decode visual key tiles and visual key positions skipped, plus each head's fallback rate.
- Ordinary BLASST softmax/PV skips for each kernel. Instrument those counts separately from QK.
- Total QK and PV work relative to each dense phase. Use actual executed tile shapes, including padding and the separate decode text/visual passes. Report verified data about executed work and distinguish it from valid attention-pair counts.

For the in-house 128×128 prefill kernel, let $A$ be the number of dense causal QK products, $S$ the number completely bypassed and $H$ the number executed at half height. The QK arithmetic reduction for equal head dimensions is

$$
100\frac{S+H/2}{A}.
$$

ModelOpt's original BLASST skip test runs after QK. The dense and original BLASST baselines need matching counters for PV and complete general computation comparisons. The current guided audit already records the complete QK bypass and half-height counters.

The arithmetic percentages describe attention-kernel work. QKV projections, the remaining model and the vision encoder contribute to generation cost.

### 2.2 Latency

Warm up and JIT-compile each variant before the timed runs. Use an identical fixed output length (16 new tokens initially, with matched 128-token long-form cases if desired). Disable sparsity logging during timing and synchronize the GPU at timing boundaries. Rotate the order of variants on the same inputs.

Report TTFT, TPOT, total generation latency, output tokens/s and p50/p95 per task and prompt-length bucket. For a given baseline, compute speedups from the absolute latencies at the same percentile, using baseline time divided by guided time. The principal latency comparison is against ModelOpt Triton BLASST.

The existing paired timing command measures ModelOpt BLASST against Guided tile. It already saves TTFT, TPOT and total wall-clock latencies. Complete the multi-arm timing integration for the dense and in-house BLASST references, the original row gate and any phase-only variants before claiming a complete latency panel.

### 2.3 Accuracy

Evaluate MME, MMMU, MMBench, GQA, POPE, ScienceQA, AI2D, VizWiz and OCRBench using their native lmms-eval scoring. Use exactly the same tokenized prompts for every arm. The accuracy experiment uses the task's normal generation limits and stopping rules. Report the native scores, absolute score deltas from dense and ModelOpt BLASST, and paired uncertainty for a representative sample size.

Start with 25 prompts per task (25 complete MME pairs). Scale the final accuracy panel to at least 100 seeded prompts per eligible task, or the full benchmark if resources permit. Preserve the original benchmark metric and sample manifest. A separate long-answer VizWiz-LF panel can expose decode quality, using its existing ROUGE-L scorer once the new tile path is connected to that runner.

### 2.4 Ablations

- Sweep prefill and decode λ over `{0.1, 0.3, 0.5, 0.7, 0.9}` on the same seeded pilot prompts. This yields 25 combinations. Evaluate each combined setting against ModelOpt BLASST at the same two λ values.
- Sweep the tile vote fraction over `{0, 0.1, 0.25, 0.5, 0.75, 1}` with fixed phase lambdas. A fraction of zero is the main method, which drops only tiles with no votes. Larger fractions also drop tiles that some heads kept.
- Isolate prefill guidance and decode guidance using unguided, prefill-only, decode-only and combined variants. The prefill-only variant uses ordinary BLASST in decode. Phase-only integration for the new tile kernel is pending.
- Compare the row gate with the whole-query tile gate and matched-budget random selection. Match visual query tile geometry and the number of visual decode keys per prompt, layer and head. Report differences in actual QK work because causal tile workloads can vary even with matched visual tile counts.

Use the pilot sweep to choose an operating point, then hold that setting fixed on the larger accuracy and latency panels.

## 3. Build and run the current implementation

The project is written in Python with Triton JIT kernels. A separate ahead-of-time CMake compilation step is unnecessary. The first CUDA run compiles the kernels for the target GPU.

### Step 1. Prepare the GPU environment

Use Linux, a CUDA-capable NVIDIA GPU, a driver compatible with the installed CUDA 13.0 PyTorch build, and Python 3.12. The previously documented GH200 environment recorded PyTorch 2.11.0+cu130, Transformers 4.57.6, Triton 3.8.0, Python 3.12 and NVIDIA ModelOpt 0.47.0.

Run the following from the extracted source directory.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip wheel setuptools

python -m pip install "torch==2.11.0+cu130" \
  --index-url https://download.pytorch.org/whl/cu130
python -m pip install "triton==3.8.0" "transformers==4.57.6" \
  "nvidia-modelopt[hf]==0.47.0" "filelock==3.32.4" \
  "qwen-vl-utils==0.0.11" pytest
python -m pip install \
  "lmms-eval @ git+https://github.com/EvolvingLMMs-Lab/lmms-eval.git@c144e905aede8153ba4e8cdf6930b66fd775e781"
python -m pip check
```

For GH200, use Linux AArch64 wheels or the cluster's matching CUDA PyTorch environment. Verify that the selected versions and wheel platform are available for the target system before freezing the final archive.

Verify CUDA and imports.

```bash
python -c 'import torch, triton, transformers, modelopt; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_name(0), triton.__version__, transformers.__version__)'
python -c 'from modelopt.torch.kernels.common.attention.triton_fa import attention; print(attention.__module__)'
```

### Step 2. Prepare the checkpoint and dataset cache

The default checkpoint is `Qwen/Qwen2.5-VL-7B-Instruct`. The benchmark runner uses lmms-eval to load task data and scoring code. On a preparation machine, set a dedicated Hugging Face cache, authenticate for permitted datasets, and run a small pilot to populate it.

```bash
export HF_HOME="$PWD/assets/hf"
export TOKENIZERS_PARALLELISM=false
```

Keep model and dataset revisions, access requirements and checksums in the final archive's asset manifest. Include the assets needed for an offline run when redistribution permits. Do not include Hugging Face access tokens.

### Step 3. Verify the kernels

Run the component tests on CUDA.

```bash
python -m pytest -q code/test_triton_guided.py \
  code/test_binary_phase_controls.py code/test_tv_guided_vv.py \
  code/test_decode_visual_links.py
```

The tests use a PyTorch numerical reference to check kernel correctness. They are component tests outside the report's Triton-only performance and accuracy measurements.

### Step 4. Run the combined tile experiment

The following current command runs the supported four-arm accuracy comparison and paired ModelOpt-versus-guided tile timing.

```bash
mkdir -p results
python code/run_image_benchmarks.py POPE \
  --comparison combined --guided-backend triton \
  --prefill-tile-gate \
  --prefill-lambda 0.9 --decode-lambda 0.3 \
  --limit 25 --sample-seed 7 --seed 7 \
  --latency-tokens 16 --latency-baseline modelopt-triton \
  --output results/pope-combined-pilot.json
```

The absence of `--latency-only` enables native accuracy scoring. In this combination the benchmark's sparse baseline runs ModelOpt Triton for scoring as well as timing, and the guided row, guided tile and random tile arms use the in-house Triton kernels.

Extend the same pilot to all nine image tasks.

```bash
python code/run_image_benchmarks.py \
  --comparison combined --guided-backend triton \
  --prefill-tile-gate \
  --prefill-lambda 0.9 --decode-lambda 0.3 \
  --limit 25 --sample-seed 7 --seed 7 --mme-pairs 25 \
  --latency-tokens 16 --latency-baseline modelopt-triton \
  --output results/image-combined-pilot.json
```

### Step 5. Run the λ ablation pilot

Use the same 25 POPE prompts at every grid point.

```bash
mkdir -p results/lambda-grid
for pre in 0.1 0.3 0.5 0.7 0.9; do
  for dec in 0.1 0.3 0.5 0.7 0.9; do
    python code/run_image_benchmarks.py POPE \
      --comparison combined --guided-backend triton \
      --prefill-tile-gate \
      --prefill-lambda "$pre" --decode-lambda "$dec" \
      --limit 25 --sample-seed 7 --seed 7 \
      --latency-tokens 16 --latency-baseline modelopt-triton \
      --output "results/lambda-grid/pre-${pre}_dec-${dec}.json" || exit 1
  done
done
```

The current runner performs a timing pass for each command. Once the full-grid timing cost is estimated from a pilot, run the larger evaluation on the selected configurations.

### Step 6. Read the current result JSON

The output records benchmark metrics, sample indices, settings, backend identifiers, per-arm sparsity counters, latency summaries and individual timing cases. The current JSON exposes these fields.

- `benchmarks.<task>.arms.<arm>.score` and `percent_of_baseline`
- `benchmarks.<task>.arms.guided.counts.triton_prefill_qk_tiles_bypassed`
- `benchmarks.<task>.arms.guided.counts.triton_prefill_qk_tiles`
- `benchmarks.<task>.arms.guided.counts.triton_prefill_half_height_qk_tiles`
- `benchmarks.<task>.arms.guided.counts.decode_visual_keys_bypassed`
- `benchmarks.<task>.latency.arms.{baseline,guided}`
- `benchmarks.<task>.latency.speedup_p50.{ttft,tpot}`

For total-generation speedup, divide `baseline.generation_seconds_p50` by `guided.generation_seconds_p50` under the latency arms.

Confirm that `arm_backends` identifies ModelOpt Triton and in-house Triton for every compared arm. Record the absolute counts and latency values in the report.

## 4. Prepare a self-contained submission ZIP

This section describes the final packaging procedure to perform on the target Linux architecture after the remaining experiment variants are integrated and validated. Python dependency wheels must match the target Python version, architecture and CUDA stack.

1. Create a staging directory named `vl-blasst-submission`. Copy this README into its root as `README.md`, include the experiment source under `code/`, the resolved dependency manifest, and all experiment scripts and required local configuration.
2. Freeze the environment with `python -m pip freeze --all > requirements.online.txt` in the verified environment. Keep the lmms-eval source commit pin in the build manifest.
3. Build or download all dependency wheels into a local wheelhouse on the target architecture. For the verified CUDA environment, begin with this command.

   ```bash
   python -m pip wheel --wheel-dir wheelhouse \
     --extra-index-url https://download.pytorch.org/whl/cu130 \
     -r requirements.online.txt
   ```

   Build any source dependency into a wheel from its pinned source before packaging. Create an offline `requirements.lock.txt` with the actual installed distribution names and versions, including transitive dependencies. Replace remote VCS references in the offline lock with the exact versions of the corresponding bundled wheels and retain the commit mapping in the build manifest.
4. Include required redistributable model and dataset assets under `assets/`, the manifest of model and dataset revisions/checksums, the source licensing notices, and representative expected output. If access or redistribution restrictions prevent bundling an asset, document the dependency and required access. A fully offline benchmark requires every needed asset.
5. On a clean compatible GPU environment, install only from the staged wheelhouse.

   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   python -m pip install --no-index --find-links wheelhouse -r requirements.lock.txt
   python -m pip check
   export HF_HOME="$PWD/assets/hf"
   export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
   ```

   Run the tests and the pilot command with network access disabled. Confirm successful kernel compilation, accuracy scoring and timing. Retain the run log and environment versions. The target machine must have a compatible NVIDIA driver and GPU.
6. Create the archive from the staging directory's parent and verify its integrity.

   ```bash
   zip -r vl-blasst-submission.zip vl-blasst-submission \
     -x '*/.venv/*' '*/__pycache__/*' '*/.pytest_cache/*' '*/.DS_Store'
   unzip -t vl-blasst-submission.zip
   ```

The archive should contain `README.md`, source code, a wheelhouse and offline dependency lock, build and asset manifests, and the required assets. The clean offline run establishes whether the submission is self-contained.

## 5. Current verification status

The whole-query tile strategy passed 78 related tests under the Triton interpreter. CUDA compilation for Hopper succeeded, including representative head dimension 128, BF16 and split-KV variants. Full-model evaluations and latency measurements for the new tile strategy still require a live NVIDIA CUDA run.

The full planned report panel also needs the dense (no skip) arm, an in-house unguided Triton BLASST baseline, phase-only tile variants, and comprehensive baseline/PV computation counters integrated into the benchmark runner. The dependency wheelhouse and final ZIP have not yet been built.
