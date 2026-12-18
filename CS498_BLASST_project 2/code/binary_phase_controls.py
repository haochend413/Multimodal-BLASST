"""Matched random masks and synchronized generation timing for binary attention."""
from argparse import SUPPRESS
from collections import Counter, defaultdict
from functools import lru_cache, partial
from math import ceil
from random import Random
from time import perf_counter

import torch

GUIDED_KV_SPLIT_MIN_TOKENS = 2048

DECODE_KEY_BUDGET_COUNTS = (
    "shared_all_kept_head_steps", "shared_partial_head_steps", "shared_all_dropped_head_steps",
    "shared_no_visual_keys_head_steps", "shared_fallback_head_steps", "shared_kept_visual_keys",
    "shared_partial_kept_visual_keys",
)
TRITON_AUDIT_COUNTS = (
    "triton_prefill_qk_tiles", "triton_prefill_qk_tiles_bypassed",
    "torch_prefill_rows_compared", "torch_prefill_row_mask_mismatches",
    "torch_decode_head_steps_compared", "torch_decode_mask_mismatches",
    "torch_decode_fallback_mismatches", "torch_exact_generated_token_matches",
)


def add_guided_kernel_arguments(parser):
    parser.add_argument("--guided-autotune", action="store_true", default=SUPPRESS,
                        help="tune Triton warp counts and pipelining at fixed skip tile geometry")
    parser.add_argument("--guided-exp2", action="store_true", default=SUPPRESS,
                        help="use base-2 score units and exponentials in guided Triton attention")
    decode = parser.add_mutually_exclusive_group()
    decode.add_argument("--guided-kv-splits", type=int, choices=(1, 2, 4, 8), default=SUPPRESS,
                        help=f"KV splits for decode at {GUIDED_KV_SPLIT_MIN_TOKENS}+ cached positions (default: 1)")
    decode.add_argument("--guided-megakernel", action="store_true", default=SUPPRESS,
                        help="run each guided decode layer in one Triton launch")
    prefill = parser.add_mutually_exclusive_group()
    prefill.add_argument("--guided-compact-prefill", action="store_true", default=SUPPRESS,
                         help="pack gated visual rows together and score them against text keys only")
    prefill.add_argument("--guided-compact-megakernel", action="store_true", default=SUPPRESS,
                         help="compact prefill with row ordering inside its single Triton launch")


def guided_kernel_options(args):
    settings = vars(args)
    return {key: settings[f"guided_{key}"] for key in ("autotune", "exp2", "kv_splits", "megakernel", "compact_prefill",
                                    "compact_megakernel")
            if f"guided_{key}" in settings}


def random_prefill_gate(visual_positions, guided, rng):
    """Match dropped rows and the sum of their causal visual ranks, per layer."""
    ranks = {position: i + 1 for i, position in enumerate(visual_positions)}
    n = len(ranks)
    result = {}
    for layer, dropped in guided.items():
        target = sum(ranks[position] for position in dropped)
        chosen = sorted(rng.sample(range(1, n + 1), len(dropped)))
        delta = target - sum(chosen)
        if delta > 0:
            limit = n
            for i in reversed(range(len(chosen))):
                increase = min(delta, limit - chosen[i])
                chosen[i] += increase
                delta -= increase
                limit = chosen[i] - 1
        elif delta < 0:
            limit = 1
            for i in range(len(chosen)):
                decrease = min(-delta, chosen[i] - limit)
                chosen[i] -= decrease
                delta += decrease
                limit = chosen[i] + 1
        assert delta == 0
        result[layer] = [visual_positions[rank - 1] for rank in chosen]
    return result


class DecodeBudgets:
    """Record visual choices and replay either tile-width budgets or key counts."""

    def __init__(self, rng=None, source=None, *, sample_keys=False, uniform=False):
        self.steps = defaultdict(list)
        self.source = source
        self.rng = rng
        self.sample_keys = sample_keys
        self.uniform = uniform
        self.tail_head_steps = 0
        self.tiles_reassigned = 0
        self.keys_reassigned = 0
        self.shared_key_counts = Counter()

    @staticmethod
    def _widths(allowed, columns, selected):
        widths = torch.zeros_like(selected, dtype=torch.long)
        widths.scatter_add_(1, columns.expand_as(allowed), allowed.long())
        return widths.cpu().tolist()

    def _replay(self, layer, widths):
        steps = self.steps[layer]
        reference = self.source.steps[layer]
        if not reference:
            # Guided generation stopped at its first token. There is no matched decode budget.
            self.tail_head_steps += len(widths)
            return None
        shared_step = len(steps) < len(reference)
        if not shared_step:
            self.tail_head_steps += len(widths)
        prior_widths, chosen, prior_fallback = reference[min(len(steps), len(reference) - 1)]
        if widths != prior_widths:
            raise ValueError("Random decode control requires the same visible visual tile geometry")
        steps.append(None)
        return chosen, prior_fallback, shared_step

    def select(self, layer, allowed, columns, selected, fallback):
        widths = self._widths(allowed, columns, selected)
        if self.source is None:
            chosen = (selected | fallback[:, None]).cpu().tolist()
            self.steps[layer].append((widths, chosen, fallback.cpu().tolist()))
            return selected, fallback
        reference = self._replay(layer, widths)
        if reference is None:
            return torch.ones_like(selected), torch.ones_like(fallback)
        chosen, prior_fallback, _ = reference
        randomized = torch.zeros_like(selected, device="cpu")
        for h, (row, keep) in enumerate(zip(widths, chosen)):
            groups = defaultdict(list)
            for index, width in enumerate(row):
                if width:
                    groups[width].append(index)
            for indices in groups.values():
                sampled = self.rng.sample(indices, sum(keep[i] for i in indices))
                randomized[h, sampled] = True
                self.tiles_reassigned += sum(not keep[i] for i in sampled)
        return randomized.to(selected.device), torch.tensor(prior_fallback, device=fallback.device)

    @staticmethod
    def _spread(keep, visible, generator):
        """Give every head the same keep rate while preserving the layer's total key count."""
        total = visible.sum().clamp(min=1)
        share = keep.sum() * visible
        even = share // total
        # Break ties between heads at random when the total does not divide evenly.
        remainder = (share % total).double() + torch.rand(keep.shape, dtype=torch.float64, device=keep.device,
                                                           generator=generator)
        rank = remainder.argsort(dim=0, descending=True).argsort(dim=0)
        return even + (rank < keep.sum() - even.sum())

    def select_keys(self, layer, allowed, columns, selected, fallback):
        reference = self._replay(layer, self._widths(allowed, columns, selected))
        if reference is None:
            return allowed, torch.ones(allowed.shape[0], dtype=torch.bool, device=allowed.device)
        chosen, prior_fallback, shared_step = reference
        guided = allowed & torch.tensor(chosen, device=allowed.device)[:, columns]
        keep = guided.sum(-1, keepdim=True)
        generator = torch.Generator(device=allowed.device).manual_seed(self.rng.getrandbits(63))
        if self.uniform:
            keep = self._spread(keep, allowed.sum(-1, keepdim=True), generator)
            prior_fallback = [False] * len(prior_fallback)
        lottery = torch.rand(allowed.shape, dtype=torch.float64, device=allowed.device, generator=generator)
        order = lottery.masked_fill(~allowed, -1.).argsort(dim=-1, descending=True)
        in_budget = torch.arange(allowed.shape[-1], device=allowed.device) < keep
        randomized = torch.zeros_like(allowed).scatter_(1, order, in_budget)
        if shared_step:
            visible = allowed.sum(-1, keepdim=True)
            has_keys = visible > 0
            partial = (keep > 0) & (keep < visible)
            all_kept, partial_steps, all_dropped, no_keys, total_kept, partial_kept, reassigned = torch.stack((
                (has_keys & (keep == visible)).sum(), partial.sum(), (has_keys & (keep == 0)).sum(),
                (~has_keys).sum(), keep.sum(), keep.masked_fill(~partial, 0).sum(),
                (randomized & ~guided).sum(),
            )).tolist()
            self.shared_key_counts.update(dict(zip(DECODE_KEY_BUDGET_COUNTS, (
                all_kept, partial_steps, all_dropped, no_keys, sum(prior_fallback), total_kept, partial_kept,
            ))))
            self.keys_reassigned += reassigned
        return randomized, torch.tensor(prior_fallback, device=allowed.device)


def case_rng(seed, index, variant):
    return Random(f"{seed}:{index}:{variant}")


def compare_guided_backends(reference, triton):
    """Compare gate decisions while both runs condition on the same token prefix."""
    prefix = 0
    for a, b in zip(reference["generated_token_ids"], triton["generated_token_ids"]):
        if a != b:
            break
        prefix += 1
    prefill, fused_prefill = reference["prefill_gate"], triton["prefill_gate"]
    if reference["visual_positions"] != triton["visual_positions"] or prefill.keys() != fused_prefill.keys():
        raise ValueError("Guided backends evaluated different prefill geometry")
    result = dict(
        torch_exact_generated_token_matches=int(reference["generated_token_ids"] == triton["generated_token_ids"]),
        torch_prefill_rows_compared=len(prefill) * len(triton["visual_positions"]),
        torch_prefill_row_mask_mismatches=sum(len(set(rows) ^ set(fused_prefill[layer]))
                                                 for layer, rows in prefill.items()),
        torch_decode_head_steps_compared=0, torch_decode_mask_mismatches=0,
        torch_decode_fallback_mismatches=0,
    )
    for layer, reference_steps in reference["decode_budgets"].steps.items():
        fused_steps = triton["decode_budgets"].steps[layer]
        for a, b in zip(reference_steps[:prefix], fused_steps[:prefix]):
            if a[0] != b[0]:
                raise ValueError("Guided backends evaluated different visible key geometry on a shared prefix")
            for widths, ref_mask, fused_mask, ref_fallback, fused_fallback in zip(a[0], a[1], b[1], a[2], b[2]):
                result["torch_decode_head_steps_compared"] += 1
                result["torch_decode_mask_mismatches"] += any(
                    width and x != y for width, x, y in zip(widths, ref_mask, fused_mask)
                )
                result["torch_decode_fallback_mismatches"] += ref_fallback != fused_fallback
    return result


@lru_cache(maxsize=4)
def modelopt_attention(prefill_lambda, decode_lambda, tile):
    from modelopt.torch.sparsity.attention_sparsity.config import SparseAttentionAttributeConfig
    from modelopt.torch.sparsity.attention_sparsity.methods.flash_skip_softmax import FlashSkipSoftmax

    simulator = FlashSkipSoftmax(SparseAttentionAttributeConfig(
        thresholds={"prefill": [prefill_lambda], "decode": [decode_lambda]},
        br=tile, bc=tile, backend="pytorch", is_causal=True, collect_stats=False,
    ).model_dump())

    def forward(*, query, key, value, attention_mask, scaling, **_):
        heads_per_kv = query.shape[1] // key.shape[1]
        key = key.repeat_interleave(heads_per_kv, dim=1)
        value = value.repeat_interleave(heads_per_kv, dim=1)
        scores = (query.float() @ key.float().transpose(-1, -2)) * scaling
        rows, keys = scores.shape[-2:]
        causal = torch.arange(keys, device=query.device) <= torch.arange(
            keys - rows, keys, device=query.device)[:, None]
        allowed = causal
        if attention_mask is not None:
            mask = attention_mask[..., -rows:, :keys]
            if mask.dtype == torch.bool:
                allowed = allowed & mask
            else:
                allowed = allowed & (mask > torch.finfo(mask.dtype).min)
                scores = scores + mask
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        keep, _ = simulator.calculate_sparsity(scores)
        scores = simulator.apply_sparsity(scores, keep).masked_fill(~(keep & allowed), -torch.inf)
        probs = scores.softmax(-1).nan_to_num().to(value.dtype)
        return (probs @ value).transpose(1, 2).contiguous()

    return forward


def modelopt_triton_attention(prefill_lambda, decode_lambda, inputs, tokens):
    """Adapt batch-one Qwen QKV to ModelOpt's fused, causal Triton kernel."""
    from modelopt.torch.kernels.common.attention.triton_fa import attention

    ids = inputs["input_ids"]
    mask = inputs.get("attention_mask")
    if ids.shape[0] != 1 or (mask is not None and (mask.shape != ids.shape or not (mask == 1).all())):
        raise ValueError("ModelOpt Triton timing requires unpadded batch-one inputs")
    prompt = ids.shape[-1]
    lengths = torch.arange(prompt + tokens, dtype=torch.int32, device=ids.device)
    start = lengths[:1]

    def forward(*, phase, query, key, value, attention_mask, scaling, **_):
        rows, keys = query.shape[-2], key.shape[-2]
        decode = phase == "decode"
        valid_length = rows == 1 and prompt < keys < len(lengths) if decode else rows == keys == prompt
        if attention_mask is not None or not valid_length:
            raise ValueError("ModelOpt Triton timing requires full causal prefill and single-token cached decode")
        # The upstream kernel takes sequence/head strides directly, so QKV can stay in the HF cache layout.
        q, k, v = (tensor[0].transpose(0, 1) for tensor in (query, key, value))
        result = attention(
            q, k, v, start, lengths[rows:rows + 1], rows,
            is_causal=not decode, softmax_scale=scaling,
            b_start_loc_k=start, b_seq_len_k=lengths[keys:keys + 1], max_input_len_k=keys,
            skip_softmax_threshold=decode_lambda if decode else prefill_lambda,
        )
        return result.unsqueeze(0)

    return forward


def timed_generation(model, inputs, tokens):
    """Measure batch-one model.generate wall time with fixed output length."""
    input_ids = inputs["input_ids"]
    device = input_ids.device
    first_token = None
    calls = 0

    def before_forward(_module, _args):
        nonlocal calls, first_token
        if calls == 1:
            torch.cuda.synchronize(device)
            first_token = perf_counter()
        calls += 1

    hook = model.register_forward_pre_hook(before_forward)
    memory_before = 0
    if input_ids.is_cuda:
        torch.cuda.reset_peak_memory_stats(device)
        memory_before = torch.cuda.memory_allocated(device)
    try:
        torch.cuda.synchronize(device)
        start = perf_counter()
        generation = dict(inputs, min_new_tokens=tokens, max_new_tokens=tokens, do_sample=False)
        generated = model.generate(**generation)
        torch.cuda.synchronize(device)
        end = perf_counter()
    finally:
        hook.remove()
    if first_token is None or generated.shape[-1] - input_ids.shape[-1] != tokens:
        raise ValueError("Latency run requires fixed-length autoregressive generation of at least two tokens")
    timing = dict(first_token_seconds=first_token - start, decode_seconds=end - first_token,
                  generation_seconds=end - start)
    if input_ids.is_cuda:
        peak = torch.cuda.max_memory_allocated(device)
        timing.update(peak_memory_bytes=peak, generation_memory_bytes=peak - memory_before)
    return generated, timing


def latency_summary(cases, variants):
    summary = {}
    for variant in variants:
        rows = [case["results"][variant] for case in cases]
        result = {}
        series = {field: [row[field] for row in rows]
                  for field in ("first_token_seconds", "decode_seconds", "generation_seconds")}
        series["tpot_seconds"] = [row["decode_seconds"] / (row["generated_tokens"] - 1) for row in rows]
        for field, values in series.items():
            values.sort()
            for percentile in (50, 95):
                result[f"{field}_p{percentile}"] = values[ceil(len(values) * percentile / 100) - 1]
        if all("peak_memory_bytes" in row for row in rows):
            result["peak_memory_bytes_max"] = max(row["peak_memory_bytes"] for row in rows)
            result["generation_memory_bytes_max"] = max(row["generation_memory_bytes"] for row in rows)
        tokens = sum(row["generated_tokens"] for row in rows)
        result["generated_tokens_per_second"] = tokens / sum(row["generation_seconds"] for row in rows)
        result["decode_tokens_per_second"] = (tokens - len(rows)) / sum(row["decode_seconds"] for row in rows)
        summary[variant] = result
    return summary


def paired_guided_latency(model, inputs, visual, tokens, prefill_lambda, decode_lambda, baseline, *, guided_first,
                          return_generation=False, **guided_options):
    """Warm and time unchanged inputs with the baseline and unaudited Triton."""
    import blasst_attn as ba
    from triton_guided import TritonGuidedAttention

    settings = dict(
        observer=None, qkv_hook=None, tv_guided_vv=None, decode_visual_links=None,
        binary_tv_pipeline=None, vv_prefix_visual=None, prefill_region_max=None,
        decode_region_max=None, collect_stats=False, record=False,
    )
    original = {key: ba.STATE[key] for key in settings}
    baseline_hook = None
    if baseline == "modelopt":
        baseline_hook = modelopt_attention(prefill_lambda, decode_lambda, ba.TILE)
    elif baseline == "modelopt-triton":
        baseline_hook = modelopt_triton_attention(prefill_lambda, decode_lambda, inputs, tokens)
    has_visual = bool(visual.any())
    num_layers = model.config.text_config.num_hidden_layers
    order = ("guided", "baseline") if guided_first else ("baseline", "guided")
    result = {}
    baseline_output = None
    try:
        ba.STATE.update(settings)
        for warmup in (True, False):
            for arm in order:
                hook = baseline_hook
                if arm == "guided" and has_visual:
                    hook = TritonGuidedAttention(visual, num_layers, tokens, prefill_lambda, decode_lambda,
                                                 **guided_options)
                ba.STATE["qkv_hook"] = hook
                with torch.inference_mode():
                    generated, elapsed = timed_generation(model, inputs, tokens)
                if not warmup:
                    result[arm] = dict(elapsed, generated_tokens=tokens)
                    if return_generation and arm == "baseline":
                        baseline_output = generated
    finally:
        ba.STATE.update(original)
    case = dict(prompt_tokens=inputs["input_ids"].shape[-1], visual_prompt=has_visual, results=result)
    return (case, baseline_output) if return_generation else case


def queued_gpu_seconds(launches):
    """GPU time of back-to-back launches, and whether all were queued before the first one ran."""
    # Earlier GPU work holds the queue, so Python launch overhead leaves no gaps between kernels.
    filler = torch.ones(8192, 8192, device="cuda")
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    torch.cuda.synchronize()
    for _ in range(2):
        filler @ filler
    start.record()
    for launch in launches:
        launch()
    queued = not start.query()
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / 1000, queued


def paired_kernel_latency(model, inputs, visual, tokens, prefill_lambda, decode_lambda, baseline, *, guided_first,
                          return_generation=False, **guided_options):
    """Time only the attention kernels, replaying BLASST's query, key and value tensors in both arms."""
    import blasst_attn as ba
    from triton_guided import TritonGuidedAttention

    if baseline != "modelopt-triton":
        raise ValueError("Kernel timing compares guided Triton with ModelOpt's Triton kernel")
    blasst = modelopt_triton_attention(prefill_lambda, decode_lambda, inputs, tokens)
    recorded = []

    def record(**call):
        recorded.append(call)
        return blasst(**call)

    settings = dict(qkv_hook=record, collect_stats=False, record=False, observer=None)
    original = {key: ba.STATE[key] for key in settings}
    num_layers = model.config.text_config.num_hidden_layers
    has_visual = bool(visual.any())
    result = {}
    with torch.inference_mode():
        try:
            ba.STATE.update(settings)
            generated = model.generate(**dict(inputs, min_new_tokens=tokens, max_new_tokens=tokens, do_sample=False))
        finally:
            ba.STATE.update(original)
        if len(recorded) != num_layers * tokens:
            raise RuntimeError("Kernel timing expected one attention call per layer and forward pass")
        for warmup in (True, False):
            for arm in ("guided", "baseline") if guided_first else ("baseline", "guided"):
                attention = blasst
                if arm == "guided" and has_visual:
                    attention = TritonGuidedAttention(visual, num_layers, tokens, prefill_lambda, decode_lambda,
                                                      **guided_options)
                    # Allocate the per-prompt buffers now, so the timed region holds only kernels.
                    attention._initialize(recorded[0]["query"])
                    attention._initialize = lambda query: None
                if warmup:
                    for call in recorded:
                        attention(**call)
                    continue
                passes = [queued_gpu_seconds([partial(attention, **call) for call in recorded[i:i + num_layers]])
                          for i in range(0, len(recorded), num_layers)]
                seconds = [elapsed for elapsed, _ in passes]
                result[arm] = dict(first_token_seconds=seconds[0], decode_seconds=sum(seconds[1:]),
                                   generation_seconds=sum(seconds), generated_tokens=tokens,
                                   unqueued_passes=sum(not queued for _, queued in passes))
    case = dict(prompt_tokens=inputs["input_ids"].shape[-1], visual_prompt=has_visual, results=result)
    return (case, generated) if return_generation else case


def guided_latency_summary(cases, protocol):
    arms = latency_summary(cases, ("baseline", "guided"))
    return dict(protocol=protocol, arms=arms, requests=len(cases),
                visual_requests=sum(case["visual_prompt"] for case in cases),
                speedup_p50={
                    "ttft": arms["baseline"]["first_token_seconds_p50"] / arms["guided"]["first_token_seconds_p50"],
                    "tpot": arms["baseline"]["tpot_seconds_p50"] / arms["guided"]["tpot_seconds_p50"],
                })


def guided_latency_protocol(tokens, baseline, **guided_options):
    from importlib.metadata import version

    protocol = dict(baseline=baseline, fixed_new_tokens=tokens, batch_size=1,
                    warmup_per_arm_per_prompt=1, arm_order="alternating", gpu=torch.cuda.get_device_name(),
                    text_only="same baseline for both arms")
    if guided_options:
        protocol["guided_kernel"] = guided_options
        if guided_options.get("kv_splits", 1) > 1:
            guided_options["kv_split_min_tokens"] = GUIDED_KV_SPLIT_MIN_TOKENS
    if baseline in ("modelopt", "modelopt-triton"):
        protocol["modelopt_version"] = version("nvidia-modelopt")
    if baseline == "modelopt-triton":
        from modelopt.torch.kernels.common.attention import triton_fa

        protocol["baseline_kernel"] = triton_fa.attention.__module__ + ".attention"
    return protocol


def print_guided_latency(report):
    baseline = report["protocol"]["baseline"]
    first, per_token = (("Prefill kernels", "decode kernels") if report["protocol"].get("scope") == "attention kernels"
                        else ("TTFT", "TPOT"))
    for arm, label in (("baseline", f"Original BLASST ({baseline})"), ("guided", "Triton guided")):
        stats = report["arms"][arm]
        print(f"  {label} · {first} p50 {stats['first_token_seconds_p50'] * 1000:.2f} ms · "
              f"{per_token} p50 {stats['tpot_seconds_p50'] * 1000:.2f} ms/token")
    speedup = report["speedup_p50"]
    print(f"  Triton p50 speedup · {first} {speedup['ttft']:.3f}× · {per_token} {speedup['tpot']:.3f}×")
