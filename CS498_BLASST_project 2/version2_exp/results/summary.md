# Version 2 results

Finished: MME, MMMU, MMBench, GQA, POPE, AI2D, OCRBench, VizWiz-LF.

## Sparsity

| Task | Prefill rows gated | V→V pairs masked | Prefill QK tiles skipped | (random) | Decode keys skipped | (random) | Decode tiles skipped | (random) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| MME | 94.96% | 92.90% | 53.02% | 52.96% | 47.67% | 49.19% | 47.86% | 34.56% |
| MMMU | 91.35% | 89.63% | 39.15% | 39.00% | 38.16% | 39.86% | 35.97% | 20.97% |
| MMBench | 88.74% | 86.52% | 7.31% | 7.31% | 47.31% | 46.51% | 49.91% | 41.93% |
| GQA | 93.30% | 90.76% | 26.86% | 26.86% | 43.93% | 43.93% | 44.70% | 37.03% |
| POPE | 93.46% | 90.99% | 25.84% | 25.84% | 42.75% | 42.75% | 43.64% | 36.62% |
| AI2D | 91.25% | 89.82% | 37.71% | 37.67% | 45.88% | 49.07% | 46.88% | 39.26% |
| OCRBench | 94.31% | 92.03% | 53.12% | 52.99% | 40.14% | 39.81% | 41.61% | 18.24% |
| VizWiz-LF | 95.57% | 92.46% | 60.02% | 59.87% | 42.91% | 43.02% | 42.79% | 15.29% |
| Pooled | 93.63% | 91.72% | 47.40% | 47.29% | 42.41% | 42.52% | 42.27% | 16.88% |

Work skipped before QK is computed. Prefill tiles count all causal tiles. Decode counts visible visual keys.

## Latency

| Task | Prompts | Median tokens | TTFT BLASST (ms) | TTFT ours | Speedup | TPOT BLASST (ms) | TPOT ours | Speedup | Full BLASST (ms) | Full ours | Speedup | Wins |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MME | 30 | 385 | 79.94 | 77.75 | 1.028× | 27.05 | 23.55 | 1.149× | 487.63 | 433.89 | 1.124× | 29/30 |
| MMMU | 30 | 395 | 82.86 | 79.69 | 1.040× | 26.55 | 23.36 | 1.136× | 488.54 | 431.53 | 1.132× | 30/30 |
| MMBench | 30 | 291 | 67.84 | 65.31 | 1.039× | 25.54 | 22.41 | 1.139× | 451.64 | 402.74 | 1.121× | 30/30 |
| GQA | 30 | 392 | 89.11 | 86.36 | 1.032× | 28.03 | 24.78 | 1.131× | 507.26 | 457.70 | 1.108× | 30/30 |
| POPE | 30 | 385 | 80.66 | 78.44 | 1.028× | 25.49 | 22.54 | 1.131× | 464.84 | 416.26 | 1.117× | 30/30 |
| AI2D | 30 | 358 | 80.73 | 78.81 | 1.024× | 27.04 | 23.74 | 1.139× | 488.48 | 434.00 | 1.126× | 30/30 |
| OCRBench | 30 | 141 | 69.92 | 66.96 | 1.044× | 28.12 | 24.96 | 1.126× | 493.78 | 442.88 | 1.115× | 30/30 |
| VizWiz-LF | 30 | 1277 | 188.70 | 189.77 | 0.994× | 26.57 | 23.23 | 1.144× | 579.43 | 534.13 | 1.085× | 30/30 |
| Pooled | 240 | 385 | 82.61 | 79.42 | 1.040× | 26.87 | 23.56 | 1.140× | 488.51 | 434.81 | 1.123× | 239/240 |

Medians. Full is prefill plus 16 output tokens. Wins counts prompts where ours is faster end to end.

## Throughput (tokens/s)

| Task | BLASST prompt | BLASST decode | BLASST output | Ours prompt | Ours decode | Ours output |
|---|---:|---:|---:|---:|---:|---:|
| MME | 5,389 | 36.85 | 31.25 | 5,422 | 41.20 | 34.16 |
| MMMU | 5,959 | 37.25 | 31.94 | 5,815 | 42.78 | 35.45 |
| MMBench | 4,112 | 39.01 | 35.34 | 4,276 | 44.53 | 39.75 |
| GQA | 4,385 | 35.37 | 31.21 | 4,515 | 40.07 | 34.75 |
| POPE | 4,851 | 39.10 | 34.33 | 5,005 | 44.38 | 38.29 |
| AI2D | 5,051 | 36.99 | 32.44 | 5,162 | 42.12 | 36.21 |
| OCRBench | 4,307 | 35.52 | 30.78 | 4,345 | 40.15 | 34.03 |
| VizWiz-LF | 6,567 | 37.59 | 27.81 | 6,469 | 42.77 | 30.21 |
| Pooled | 5,275 | 37.17 | 31.74 | 5,314 | 42.19 | 35.14 |

Prompt is prompt tokens / TTFT. Output is generated tokens / total time. Batch size one.

## Peak GPU memory

| Task | BLASST total (GiB) | Ours total (GiB) | BLASST generation (MiB) | Ours generation (MiB) |
|---|---:|---:|---:|---:|
| MME | 15.750 | 15.764 | 257.3 | 270.9 |
| MMMU | 15.768 | 15.781 | 275.3 | 288.8 |
| MMBench | 15.556 | 15.559 | 75.2 | 78.2 |
| GQA | 15.591 | 15.597 | 108.1 | 114.0 |
| POPE | 15.597 | 15.603 | 112.8 | 119.8 |
| AI2D | 15.749 | 15.764 | 256.8 | 271.8 |
| OCRBench | 15.749 | 15.764 | 255.9 | 270.8 |
| VizWiz-LF | 15.752 | 15.766 | 259.7 | 273.5 |
| Pooled | 15.768 | 15.781 | 275.3 | 288.8 |

Largest value over prompts, from PyTorch's allocator. Total includes weights. Generation excludes them.

## Accuracy

| Task | BLASST | Ours | Random | Ours % of BLASST | Random % of BLASST |
|---|---:|---:|---:|---:|---:|
| MME | 2350 | 2050 | 2200 | 87.2% | 93.6% |
| MMMU | 0.5333 | 0.4667 | 0.5 | 87.5% | 93.8% |
| MMBench | 96.67 | 86.67 | 83.33 | 89.7% | 86.2% |
| GQA | 0.8 | 0.7667 | 0.7667 | 95.8% | 95.8% |
| POPE | 0.8 | 0.8 | 0.7667 | 100.0% | 95.8% |
| AI2D | 0.8667 | 0.6 | 0.6333 | 69.2% | 73.1% |
| OCRBench | 0.9 | 0.6333 | 0.6333 | 70.4% | 70.4% |
| VizWiz-LF | 17.89 | 16.46 | 16.2 | 92.0% | 90.5% |
| Mean |  |  |  | 86.5% | 87.4% |

Native task scores. MME is perception plus cognition. VizWiz-LF is ROUGE-L. Random matches our visual row and key budgets.
