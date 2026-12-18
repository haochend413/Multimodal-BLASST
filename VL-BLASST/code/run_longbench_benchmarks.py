# SPDX-License-Identifier: Apache-2.0
"""Time the prepared LongBench V1 subset with the existing BLASST harness.

This text-only benchmark compares dense and calibrated ModelOpt Triton
attention on the same model and prompts. The visual gate is not applicable.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path

from prepare_longbench_study import THRESHOLD_SCALE_FACTORS


def load_requests(directory, limit):
    manifest = json.loads((directory / "manifest.json").read_text())
    if manifest["schema"] != "blasst-longbench-manifest-v1":
        raise ValueError("Expected a prepared LongBench V1 manifest")
    samples = manifest["samples"]
    requests = [json.loads(line) for line in (directory / "requests.jsonl").read_text().splitlines()]
    if len(samples) != len(requests):
        raise ValueError("Manifest and timing request counts differ")
    for sample, request in zip(samples, requests):
        if sample["task_id"] != request["task_id"] or sample["prompt_tokens"] != len(request["input_ids"]):
            raise ValueError("Manifest and timing request IDs or lengths differ")
    if limit is not None and not 1 <= limit <= len(samples):
        raise ValueError(f"Limit must be between 1 and {len(samples)}")
    return manifest, list(zip(samples, requests))[:limit]


def make_audit():
    return {
        phase: dict(tiles=0, tiles_skipped=0, audited_calls=0, dense_calls=0)
        for phase in ("prefill", "decode")
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--sparsities", type=int, nargs="+", default=[0, 50, 70],
                        choices=list(THRESHOLD_SCALE_FACTORS))
    parser.add_argument("--limit", type=int)
    parser.add_argument("--latency-tokens", type=int, help="override the prepared fixed output length")
    parser.add_argument("--measure-sparsity", action="store_true", help="separate audited generation pass")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if 0 not in args.sparsities or len(set(args.sparsities)) != len(args.sparsities):
        parser.error("Specify unique target sparsities including the dense baseline (0)")
    directory = args.data_dir.expanduser()
    manifest, requests = load_requests(directory, args.limit)
    tokens = (manifest["protocol"]["timing_output_tokens"]
              if args.latency_tokens is None else args.latency_tokens)
    if tokens < 2:
        parser.error("Fixed output length must be at least two tokens")

    import torch
    from transformers import AutoModelForCausalLM
    import blasst_attn as ba
    from binary_phase_controls import latency_summary, modelopt_triton_attention, timed_generation
    from tile_calibration import write_json

    if not torch.cuda.is_available():
        parser.error("A CUDA GPU is required")
    protocol = manifest["protocol"]
    model_id = protocol["model"]
    revision = protocol["tokenizer_revision"]
    print(f"Loading {model_id}@{revision}", flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=torch.bfloat16,
        device_map="cuda", attn_implementation="sdpa",
    ).eval()
    ba.use_blasst(model)
    if model.config._attn_implementation != "blasst":
        raise RuntimeError("Transformers did not activate the BLASST attention hook")

    factors = {
        ("dense" if percent == 0 else f"blasst-{percent}"):
            dict(zip(("prefill", "decode"), THRESHOLD_SCALE_FACTORS[percent]))
        for percent in args.sparsities
    }
    arms = list(factors)
    audits = {arm: make_audit() for arm in arms if arm != "dense"}
    settings = dict(
        benchmark="LongBench V1", model=model_id, revision=revision, batch_size=1,
        gpu=torch.cuda.get_device_name(), fixed_new_tokens=tokens,
        attention_implementation="modelopt-triton", transformers_version=version("transformers"),
        modelopt_version=version("nvidia-modelopt"), threshold_scale_factors=factors,
        threshold_rule="scale / current KV length; disable skip when scale exceeds KV length",
        warmup_per_arm_per_prompt=1, arm_order="rotating",
        sample_seed=manifest["selection"]["seed"],
        manifest_sha256=sha256((directory / "manifest.json").read_bytes()).hexdigest(),
        requests_sha256=sha256((directory / "requests.jsonl").read_bytes()).hexdigest(),
    )
    cases = []
    previous_hook = ba.STATE["qkv_hook"]
    try:
        with torch.inference_mode():
            for index, (sample, request) in enumerate(requests):
                input_ids = torch.tensor([request["input_ids"]], dtype=torch.long, device="cuda")
                inputs = dict(input_ids=input_ids, attention_mask=torch.ones_like(input_ids))
                order = arms[index % len(arms):] + arms[:index % len(arms)]
                result = {}
                for arm in order:
                    # Reuse the original harness's timer and causal QKV adapter.
                    hook = modelopt_triton_attention(0., 0., inputs, tokens,
                                                     threshold_scale_factors=factors[arm])
                    ba.STATE["qkv_hook"] = hook
                    timed_generation(model, inputs, tokens)
                    _, elapsed = timed_generation(model, inputs, tokens)
                    result[arm] = dict(elapsed, generated_tokens=tokens)
                    if args.measure_sparsity and arm != "dense":
                        ba.STATE["qkv_hook"] = modelopt_triton_attention(
                            0., 0., inputs, tokens, threshold_scale_factors=factors[arm],
                            sparsity_counts=audits[arm],
                        )
                        model.generate(**inputs, min_new_tokens=tokens, max_new_tokens=tokens, do_sample=False)
                        torch.cuda.synchronize()
                cases.append(dict(id=sample["id"], task=sample["task"],
                                  prompt_tokens=input_ids.shape[-1], results=result))
                print(f"{index + 1}/{len(requests)} {sample['task']} · {sample['prompt_tokens']} tokens", flush=True)
                summary = latency_summary(cases, arms)
                speedups = {
                    arm: {
                        field: summary["dense"][metric] / summary[arm][metric]
                        for field, metric in (
                            ("ttft", "first_token_seconds_p50"),
                            ("tpot", "tpot_seconds_p50"),
                            ("total", "generation_seconds_p50"),
                        )
                    } for arm in arms
                }
                report = dict(protocol=settings, requests=len(cases), arms=summary,
                              speedup_p50=speedups, latency_cases=cases)
                if args.measure_sparsity:
                    report["sparsity_audit"] = {
                        arm: {
                            phase: dict(counters, fraction_of_audited_tiles_skipped=(
                                counters["tiles_skipped"] / counters["tiles"] if counters["tiles"] else None
                            ))
                            for phase, counters in phases.items()
                        } for arm, phases in audits.items()
                    }
                write_json(args.output.expanduser(), report)
    finally:
        ba.STATE["qkv_hook"] = previous_hook

    for arm in arms:
        stats = summary[arm]
        print(f"{arm}: TTFT={stats['first_token_seconds_p50'] * 1000:.2f} ms, "
              f"TPOT={stats['tpot_seconds_p50'] * 1000:.2f} ms/token, "
              f"total={stats['generation_seconds_p50'] * 1000:.2f} ms, "
              f"speedup={speedups[arm]['total']:.3f}x")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
