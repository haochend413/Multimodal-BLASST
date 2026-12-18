# SPDX-License-Identifier: Apache-2.0
"""Run the existing matched benchmark with either guided decoder.

Profile only the measured calls, after each arm's warmup. The optional
unprofiled mode measures wall time without profiler instrumentation.
"""
import argparse
from collections import defaultdict
import json
from pathlib import Path
from statistics import median
import sys

import torch

import binary_phase_controls as bc
import blasst_attn as ba
import triton_guided
from triton_guided_fused import FusedTritonGuidedAttention

OriginalGuidedAttention = triton_guided.TritonGuidedAttention
SCOPE = {"prefill": "VL-BLASST PROFILE PREFILL", "decode": "VL-BLASST PROFILE DECODE"}
KERNEL_NAMES = ("_prefill", "_decode_text", "_decode_attend", "_decode_fused", "_merge_decode", "_attn_fwd")


def profile_generation(original, model, inputs, tokens):
    hook = ba.STATE["qkv_hook"]
    if hook is None:
        raise RuntimeError("The paired timing pass did not install an attention hook")
    arm = "guided" if isinstance(hook, OriginalGuidedAttention) else "baseline"

    def scoped_hook(**kwargs):
        with torch.profiler.record_function(SCOPE[kwargs["phase"]]):
            return hook(**kwargs)

    ba.STATE["qkv_hook"] = scoped_hook
    try:
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            result = original(model, inputs, tokens)
    finally:
        ba.STATE["qkv_hook"] = hook

    scopes = {event.key: event for event in prof.key_averages()}
    prefill, decode = (scopes[SCOPE[phase]] for phase in ("prefill", "decode"))
    layers = model.config.text_config.num_hidden_layers
    if prefill.count != layers or decode.count != layers * (tokens - 1):
        raise RuntimeError(
            f"Unexpected attention call counts: {prefill.count} prefill, {decode.count} decode, {layers} layers"
        )
    if prefill.device_time_total <= 0 or decode.device_time_total <= 0:
        raise RuntimeError("CUDA kernel time was not attributed to both attention scopes")
    kernels = defaultdict(lambda: {"calls": 0, "gpu_ms": 0.0})
    for event in prof.events():
        if event.device_type != torch.autograd.DeviceType.CUDA:
            continue
        # Kineto can project record_function annotations onto the GPU timeline.
        # Those ranges are not launches and must not enter the kernel summary.
        if event.is_user_annotation or event.name in SCOPE.values():
            continue
        name = next((name for name in KERNEL_NAMES if name in event.name), None)
        if name is not None:
            kernels[name]["calls"] += 1
            kernels[name]["gpu_ms"] += event.device_time_total / 1000

    # BLASST divides the dense workload by kernel time, so skipped work raises both rates.
    config = model.config.text_config
    prompt, heads = inputs["input_ids"].shape[-1], config.num_attention_heads
    head_dim = config.hidden_size // heads
    flops = layers * bc.causal_prefill_flops(prompt, heads, head_dim)
    traffic = layers * sum(
        bc.decode_step_bytes(prompt + step, heads, config.num_key_value_heads, head_dim, model.dtype.itemsize)
        for step in range(1, tokens)
    )

    # Profiler times are in microseconds.
    sample = dict(
        arm=arm,
        prompt_tokens=prompt,
        prefill_tflops_per_second=flops / prefill.device_time_total / 1e6,
        decode_tb_per_second=traffic / decode.device_time_total / 1e6,
        generated_tokens=tokens,
        prefill_gpu_ms=prefill.device_time_total / 1000,
        decode_gpu_ms_per_token=decode.device_time_total / 1000 / (tokens - 1),
        prefill_calls=prefill.count,
        decode_calls=decode.count,
        named_kernels=dict(kernels),
    )
    return result, sample


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="All other arguments are passed to run_image_benchmarks.py.",
    )
    parser.add_argument("--variant", choices=("original", "fused"), default="fused")
    parser.add_argument("--unprofiled", action="store_true", help="measure ordinary wall-clock latency")
    parser.add_argument("--profile-output", type=Path, help="optional attention-profile JSON report")
    args, benchmark_args = parser.parse_known_args()
    if not args.unprofiled and "--latency-only" not in benchmark_args:
        parser.error("Profiling requires --latency-only")
    if args.unprofiled and args.profile_output:
        parser.error("--profile-output requires profiling")
    if args.profile_output and not any(
        arg == "--output" or arg.startswith("--output=") for arg in benchmark_args
    ):
        benchmark_output = args.profile_output.with_name(args.profile_output.stem + "-benchmark.json")
        benchmark_args.extend(("--output", str(benchmark_output)))
    if args.variant == "fused":
        triton_guided.TritonGuidedAttention = FusedTritonGuidedAttention

    samples = {"baseline": [], "guided": []}
    original_timing = bc.timed_generation
    calls = 0

    def timed(model, inputs, tokens):
        nonlocal calls
        # paired_guided_latency warms each arm, then measures each arm.
        measuring = calls % 4 >= 2
        calls += 1
        if not measuring:
            return original_timing(model, inputs, tokens)
        result, sample = profile_generation(original_timing, model, inputs, tokens)
        samples[sample["arm"]].append(sample)
        return result

    if not args.unprofiled:
        bc.timed_generation = timed
    original_argv = sys.argv
    try:
        sys.argv = [original_argv[0], *benchmark_args]
        from run_image_benchmarks import main as benchmark
        benchmark()
    finally:
        bc.timed_generation = original_timing
        triton_guided.TritonGuidedAttention = OriginalGuidedAttention
        sys.argv = original_argv

    if args.unprofiled:
        return
    if not samples["baseline"] or len(samples["baseline"]) != len(samples["guided"]):
        raise RuntimeError("The profiler did not collect matched visual baseline and guided samples")

    medians = {}
    for label, field in (("Prefill", "prefill_gpu_ms"), ("Decode/token", "decode_gpu_ms_per_token")):
        baseline, guided = (median(sample[field] for sample in samples[arm]) for arm in ("baseline", "guided"))
        medians[field] = dict(baseline=baseline, guided=guided, speedup=baseline / guided)
        print(f"{label}: baseline={baseline:.3f} ms, {args.variant}={guided:.3f} ms, speedup={baseline / guided:.3f}x")

    for label, field, unit in (
        ("GPU computational throughput (prefill)", "prefill_tflops_per_second", "TFLOP/s"),
        ("GPU memory bandwidth (decode)", "decode_tb_per_second", "TB/s"),
    ):
        baseline, guided = (median(sample[field] for sample in samples[arm]) for arm in ("baseline", "guided"))
        medians[field] = dict(baseline=baseline, guided=guided, ratio=guided / baseline)
        print(f"{label}: baseline={baseline:.3f} {unit}, {args.variant}={guided:.3f} {unit}, "
              f"ratio={guided / baseline:.3f}x")

    # CUDA activity names independently show whether the expected kernels launched.
    for arm, items in samples.items():
        names = sorted({name for item in items for name in item["named_kernels"]})
        for name in names:
            counts = [item["named_kernels"].get(name, {}).get("calls", 0) for item in items]
            times = [item["named_kernels"].get(name, {}).get("gpu_ms", 0.) for item in items]
            print(f"{arm} {name}: median launches/request={median(counts):g}, total GPU ms/request={median(times):.3f}")

    if args.profile_output:
        args.profile_output.parent.mkdir(parents=True, exist_ok=True)
        args.profile_output.write_text(json.dumps(
            dict(variant=args.variant, samples=samples, medians=medians), indent=2
        ) + "\n")


if __name__ == "__main__":
    main()
