"""Evaluate standard BLASST and guided versus random attention gates with lmms-eval."""
from __future__ import annotations

import argparse
from array import array
from collections import Counter, defaultdict
from hashlib import sha256
from importlib.metadata import version
import json
from numbers import Real
from pathlib import Path
from random import Random
from types import SimpleNamespace
import zlib

import torch

import blasst_attn as ba
from attention_study import visual_token_mask
from binary_phase_controls import (
    DECODE_KEY_BUDGET_COUNTS, DecodeBudgets, add_guided_kernel_arguments, guided_kernel_options,
    guided_latency_protocol, guided_latency_summary,
    modelopt_triton_attention, paired_guided_latency, print_guided_latency, random_prefill_gate,
)
from decode_visual_links import DECODE_HISTORY_COUNTS, DECODE_LINK_COUNTS, DecodeVisualLinks
from long_vlm_tasks import (
    DEFAULT_ROOT, MAX_PIXELS, MIN_PIXELS, PREPARED_BENCHMARKS, keep_first, lmms_task_config, load_manifest,
    sample_summary,
)
from post_blasst_tiles import PostBLASSTTiles
from tile_calibration import write_json
from tv_guided_vv import TVGuidedVV


# MME's headline score is the sum of its perception and cognition scores.
BENCHMARKS = {
    "MME": ("mme", "mme_perception_score,none", "mme_cognition_score,none"),
    "MMMU": ("mmmu_val", "mmmu_acc,none"),
    "MMBench": ("mmbench_en_dev_static", "gpt_eval_score,none"),
    "GQA": ("gqa", "exact_match,none"),
    "POPE": ("pope", "pope_accuracy,none"),
    "ScienceQA": ("scienceqa_img", "exact_match,none"),
    "AI2D": ("ai2d", "exact_match,flexible-extract"),
    "VizWiz": ("vizwiz_vqa_val", "exact_match,none"),
    "OCRBench": ("ocrbench", "ocrbench_accuracy,none"),
}
ANY_VOTE_BENCHMARKS = ("MMBench", "GQA", "POPE", "ScienceQA", "AI2D", "VizWiz", "OCRBench")
EVAL_SEEDS = dict(random_seed=0, numpy_random_seed=1234, torch_random_seed=1234, fewshot_random_seed=1234)


def mmmu_visuals(doc):
    """Adapt MMMU's keyword-only image option to lmms-eval's visual callback."""
    from lmms_eval.tasks.mmmu.utils import mmmu_doc_to_visual

    return mmmu_doc_to_visual(doc)


class PrefillRun:
    def __init__(self, args, arm, reference_masks):
        self.args = args
        self.arm = arm
        self.reference_masks = reference_masks
        self.comparison = getattr(args, "comparison", "pair-matched")
        self.tile_size = getattr(args, "tile_size", ba.TILE)
        self.policy = None
        self.prompt_ids = sha256()
        self.counts = Counter(visual_prompts=0, text_only_prompts=0, vv_pairs=0, vv_pairs_bypassed=0,
                              gateable_rows=0, dropped_rows=0)
        if arm == "random" and self.comparison != "post-blasst-tiles":
            self.counts.update(dropped_rows_reassigned=0, gated_masks=0, gated_masks_changed=0)

    def finish_prompt(self):
        if self.policy is None:
            return
        rows = self.policy.layers
        if len(rows) != self.num_layers:
            raise RuntimeError("Did not observe every language-model prefill layer")
        for row in rows:
            self.counts["vv_pairs"] += row["vv_pairs"]
            self.counts["vv_pairs_bypassed"] += row["vv_pairs_bypassed"]
            self.counts["gateable_rows"] += row["visual_query_tokens_gateable"]
            self.counts["dropped_rows"] += row["visual_query_tokens"] - row["visual_query_tokens_selected"]
            if self.arm == "random" and self.comparison != "post-blasst-tiles":
                guided_rows, guided_pairs = self.guided_layers[row["layer"]]
                dropped = row["dropped_token_positions"]
                pair_matched = self.comparison in ("pair-matched", "full-vv")
                if len(dropped) != len(guided_rows) or (pair_matched and row["vv_pairs_bypassed"] != guided_pairs):
                    raise RuntimeError(f"Unmatched random budget at visual prompt {self.counts['visual_prompts']}, "
                                       f"layer {row['layer']}")
                if guided_rows:
                    reassigned = len(set(dropped).difference(guided_rows))
                    self.counts["dropped_rows_reassigned"] += reassigned
                    self.counts["gated_masks"] += 1
                    self.counts["gated_masks_changed"] += reassigned > 0
        if self.comparison == "post-blasst-tiles":
            self.counts.update(self.policy.tile_pruning.counts)
            if self.arm == "baseline":
                self.reference_masks[self.counts["visual_prompts"]] = (
                    self.prompt_key, self.policy.tile_pruning.reference
                )
        elif self.arm == "guided":
            self.reference_masks[self.counts["visual_prompts"]] = self.prompt_key, {
                row["layer"]: (array("I", row["dropped_token_positions"]), row["vv_pairs_bypassed"])
                for row in rows
            }
        self.policy = None
        ba.STATE["tv_guided_vv"] = None

    def before_forward(self, model, positional, kwargs):
        ids = positional[0] if positional else kwargs.get("input_ids")
        if ids is None or ids.shape[-1] == 1:
            return
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError("The V→V gate requires one prompt per batch")
        self.finish_prompt()
        ids = ids[0].cpu()
        prompt_key = sha256(ids.numpy().tobytes()).hexdigest()
        self.prompt_ids.update(prompt_key.encode())
        config = model.config
        self.num_layers = config.text_config.num_hidden_layers
        visual = visual_token_mask(ids, image_token_id=config.image_token_id, video_token_id=config.video_token_id)
        if not visual.any():
            self.counts["text_only_prompts"] += 1
            return
        self.counts["visual_prompts"] += 1
        prompt_number = self.counts["visual_prompts"]
        self.prompt_key = prompt_key
        drop_seed = f"{self.args.seed}:{prompt_number}:{prompt_key}"
        self.start_visual_prompt(visual, prompt_number, drop_seed)

    def start_visual_prompt(self, visual, prompt_number, drop_seed):
        replay = None
        tile_pruning = None
        if self.comparison == "post-blasst-tiles":
            reference = None
            if self.arm != "baseline":
                if self.arm == "random":
                    baseline_key, reference = self.reference_masks.pop(prompt_number, (None, None))
                else:
                    baseline_key, reference = self.reference_masks.get(prompt_number, (None, None))
                if baseline_key != self.prompt_key:
                    raise RuntimeError(f"{self.arm} arm did not receive baseline visual prompt {prompt_number}")
            tile_pruning = PostBLASSTTiles(visual, self.tile_size, self.arm, self.args.drop_percent, drop_seed, reference)
        elif self.arm == "random":
            guided_key, self.guided_layers = self.reference_masks.pop(prompt_number, (None, None))
            if guided_key != self.prompt_key:
                raise RuntimeError(f"Random arm did not receive the same visual prompt {prompt_number} as guided")
            if self.comparison == "pair-matched":
                replay = random_prefill_gate(
                    visual.nonzero().flatten().tolist(),
                    {layer: dropped for layer, (dropped, _) in self.guided_layers.items()},
                    Random(f"{drop_seed}:matched-vv"),
                )
            elif self.comparison == "full-vv":
                drop_seed += ":full-vv-random"
            elif self.comparison in ("any-vote", "combined"):
                positions = visual.nonzero().flatten().tolist()
                replay = {layer: Random(f"{drop_seed}:{layer}:any-vote").sample(positions, len(dropped))
                          for layer, (dropped, _) in self.guided_layers.items()}
        token_drop_percent = self.args.drop_percent
        if self.arm == "baseline" or tile_pruning is not None:
            token_drop_percent = 0
        self.policy = TVGuidedVV(
            visual, self.tile_size, None, token_gate="vv", start_layer=self.args.start_layer,
            token_drop_percent=token_drop_percent, full_vv=self.comparison == "full-vv", tile_pruning=tile_pruning,
            random_drop=self.arm not in ("guided", "guided_torch"), drop_seed=drop_seed, replay=replay,
        )
        ba.STATE["tv_guided_vv"] = self.policy


class DecodeRun(PrefillRun):
    def __init__(self, args, arm, reference_masks):
        super().__init__(args, arm, reference_masks)
        self.counts = Counter(visual_prompts=0, text_only_prompts=0)
        if arm != "baseline":
            self.counts.update(dict.fromkeys((*DECODE_LINK_COUNTS, *DECODE_HISTORY_COUNTS), 0))
        if arm == "random":
            self.counts.update(decode_visual_keys_reassigned=0, random_only_head_steps=0, guided_only_head_steps=0)
            self.counts.update(dict.fromkeys(DECODE_KEY_BUDGET_COUNTS, 0))

    def start_visual_prompt(self, visual, prompt_number, drop_seed):
        if self.arm == "baseline":
            return
        budgets = DecodeBudgets() if self.arm != "guided_torch" else None
        if self.arm == "random":
            guided_key, packed = self.reference_masks.pop(prompt_number, (None, None))
            if guided_key != self.prompt_key:
                raise RuntimeError(f"Random arm did not receive the same visual prompt {prompt_number} as guided")
            budgets.steps.update({int(layer): steps for layer, steps in json.loads(zlib.decompress(packed)).items()})
            budgets = DecodeBudgets(Random(f"{drop_seed}:decode"), budgets, sample_keys=True)
        self.policy = DecodeVisualLinks(visual, self.tile_size, extend_history=True, budgets=budgets)
        ba.STATE["decode_visual_links"] = self.policy

    def finish_prompt(self):
        if self.policy is None:
            return
        if len(self.policy.layers) != self.num_layers:
            raise RuntimeError("Did not record links for every language-model prefill layer")
        self.counts.update(self.policy.counts)
        budgets = self.policy.budgets
        if self.arm == "guided":
            # Only retain the compressed replay trace across prompts.
            packed = zlib.compress(json.dumps(budgets.steps, separators=(",", ":")).encode())
            self.reference_masks[self.counts["visual_prompts"]] = self.prompt_key, packed
        elif self.arm == "random":
            accumulate_decode_replay(self.counts, budgets)
        self.policy = None
        ba.STATE["decode_visual_links"] = None


def accumulate_decode_replay(counts, budgets):
    counts["decode_visual_keys_reassigned"] += budgets.keys_reassigned
    counts.update(budgets.shared_key_counts)
    counts["random_only_head_steps"] += budgets.tail_head_steps
    counts["guided_only_head_steps"] += sum(
        max(len(steps) - len(budgets.steps[layer]), 0) * len(steps[0][0])
        for layer, steps in budgets.source.steps.items() if steps
    )


def triton_options(args):
    options = guided_kernel_options(args)
    if hasattr(args, "prefill_tile_vote_fraction"):
        options["tile_vote_fraction"] = args.prefill_tile_vote_fraction
    return options


def sample_prefill_tiles(visual, guided_rows, rng, tile_size):
    """Sample whole tile groups with matching visual widths and mixed/pure geometry."""
    groups = defaultdict(list)
    positions = {}
    for tile, chunk in enumerate(visual.split(tile_size)):
        rows = (chunk.nonzero().flatten() + tile * tile_size).tolist()
        if rows:
            geometry = len(chunk), len(rows)
            groups[geometry].append(tile)
            positions[tile] = rows
    guided_tiles = {position // tile_size for position in guided_rows}
    return sorted(
        position for candidates in groups.values()
        for tile in rng.sample(candidates, len(guided_tiles.intersection(candidates)))
        for position in positions[tile]
    )


class TritonRun(PrefillRun):
    def __init__(self, args, arm, reference_masks, decode_tokens):
        super().__init__(args, arm, reference_masks)
        self.decode_tokens = decode_tokens
        self.counts.update(dict.fromkeys(DECODE_LINK_COUNTS, 0))
        if arm == "random":
            self.counts.update(dict.fromkeys(DECODE_KEY_BUDGET_COUNTS, 0))

    def start_visual_prompt(self, visual, prompt_number, drop_seed):
        from triton_guided import TritonGuidedAttention

        options = triton_options(self.args)
        if self.arm == "guided_row":
            options.pop("tile_vote_fraction")
        prefill_replay, decode_replay = None, None
        if self.arm == "random":
            guided_key, packed = self.reference_masks.pop(prompt_number, (None, None))
            if guided_key != self.prompt_key:
                raise RuntimeError(f"Random arm did not receive the same visual prompt {prompt_number} as guided")
            prefill, decode = json.loads(zlib.decompress(packed))
            positions = visual.nonzero().flatten().tolist()
            prefill_replay = {}
            for layer, rows in prefill.items():
                rng = Random(f"{drop_seed}:{layer}:any-vote")
                prefill_replay[int(layer)] = (
                    sample_prefill_tiles(visual, rows, rng, self.tile_size) if "tile_vote_fraction" in options
                    else rng.sample(positions, len(rows))
                )
            self.counts["dropped_rows_reassigned"] += sum(
                len(set(rows) - set(prefill[str(layer)])) for layer, rows in prefill_replay.items()
            )
            source = DecodeBudgets()
            source.steps.update({int(layer): steps for layer, steps in decode.items()})
            decode_replay = DecodeBudgets(Random(f"{drop_seed}:decode"), source, sample_keys=True)
        self.policy = TritonGuidedAttention(
            visual, self.num_layers, self.decode_tokens, self.args.prefill_lambda, self.args.decode_lambda,
            audit=True, prefill_replay=prefill_replay, decode_replay=decode_replay,
            **options,
        )
        ba.STATE["qkv_hook"] = self.policy

    def finish_prompt(self):
        if self.policy is None:
            return
        if any(length < self.policy.prompt for length in self.policy.lengths):
            raise RuntimeError("Triton did not observe every language-model prefill layer")
        trace = self.policy.audit_result()
        prefill = trace["tv_guided_vv"]
        self.counts.update(prefill)
        self.counts["gateable_rows"] += prefill["visual_query_tokens_gateable"]
        self.counts["dropped_rows"] += prefill["visual_query_tokens"] - prefill["visual_query_tokens_selected"]
        self.counts.update(trace["decode_visual_links"])
        self.counts.update(trace["attention_tiles"])
        budgets = trace["decode_budgets"]
        if self.arm == "guided":
            packed = zlib.compress(json.dumps((trace["prefill_gate"], budgets.steps), separators=(",", ":")).encode())
            self.reference_masks[self.counts["visual_prompts"]] = self.prompt_key, packed
        elif self.arm == "random":
            accumulate_decode_replay(self.counts, budgets)
        self.policy = None
        ba.STATE["qkv_hook"] = None


def load_task(task, task_config, manager):
    if isinstance(task_config, dict):
        return manager.load_config(task_config)[task]
    return manager.load_task_or_group(task_config)[task]


def sampled_task(task, task_config, manager, limit, seed):
    """Subset the media and scoring views with the same original row indices."""
    prepared = load_task(task, task_config, manager)
    split = prepared.config.test_split if prepared.has_test_docs() else prepared.config.validation_split
    docs = prepared.eval_docs_no_media
    rng = Random(f"{seed}:{task}")
    population = len(docs)
    if task == "mme":
        if limit % 2:
            raise ValueError("MME requires an even sample size")
        pairs_by_category = defaultdict(lambda: defaultdict(list))
        for index, row in enumerate(docs.select_columns(["category", "question_id"])):
            pairs_by_category[row["category"]][row["question_id"]].append(index)
        groups = [list(pairs.values()) for pairs in pairs_by_category.values()]
        if any(len(pair) != 2 for group in groups for pair in group):
            raise ValueError("MME dataset contains incomplete question pairs")
        if not len(groups) <= limit // 2 <= sum(map(len, groups)):
            raise ValueError("MME sample size must cover all categories with complete question pairs")
        selected = [group.pop(rng.randrange(len(group))) for group in groups]
        selected.extend(rng.sample([pair for group in groups for pair in group], limit // 2 - len(selected)))
        indices = sorted(index for pair in selected for index in pair)
    else:
        eligible = range(len(docs))
        if task == "mmbench_en_dev_static":
            # Its circular scorer counts only original questions as score anchors.
            eligible = [index for index, row in enumerate(docs.select_columns(["index"])) if row["index"] < 1_000_000]
        population = len(eligible)
        if limit > population:
            raise ValueError(f"{task} has {population} eligible examples, fewer than the requested {limit}")
        indices = sorted(rng.sample(eligible, limit))
    prepared.dataset[split] = prepared.dataset[split].select(indices)
    if prepared.dataset_no_image is not prepared.dataset:
        prepared.dataset_no_image[split] = docs.select(indices)
    return prepared, indices, population


def evaluate_arm(model, args, arm, task, side_output, simple_evaluate, task_manager, reference_masks,
                 prepared_task=None, latency_protocol=None):
    comparison = args.comparison
    latency_only = getattr(args, "latency_only", False)
    fused_accuracy = latency_protocol is not None and (
        latency_protocol["baseline"] == "modelopt-triton" and not latency_only
    )
    fused_baseline = arm == "baseline" and fused_accuracy
    # lmms-eval 0.7.4 passes options positionally to visual callbacks with two parameters.
    task_config = prepared_task
    if task_config is None:
        task_config = {"task": task, "doc_to_visual": mmmu_visuals} if task == "mmmu_val" else task
    use_triton = getattr(args, "guided_backend", "torch") == "triton" and arm in ("guided", "guided_row", "random")
    runs = []
    if use_triton and not latency_only:
        if prepared_task is None:
            from lmms_eval.evaluator import _enable_reentrant_filelocks

            _enable_reentrant_filelocks()
            task_config = load_task(task, task_config, task_manager)
        generation = task_config.config.generation_kwargs or {}
        decode_tokens = 128 if task == "vizwiz_vqa_val" else generation.get("max_new_tokens")
        if not isinstance(decode_tokens, int) or decode_tokens < 1:
            raise ValueError(f"{task}: Triton audit requires a positive task max_new_tokens")
        runs.append(TritonRun(args, arm, reference_masks.setdefault("triton", {}), decode_tokens))
    elif fused_baseline:
        runs.append(DecodeRun(args, arm, {}))
    elif not latency_only:
        for mode, runner in (("prefill", PrefillRun), ("decode", DecodeRun)):
            if (mode == "prefill" and comparison != "decode-only") or (
                mode == "decode" and comparison in ("decode-only", "combined")
            ):
                runs.append(runner(args, arm, reference_masks.setdefault(mode, {})))
    ba.set_threshold(args.prefill_lambda)
    ba.set_decode_threshold(args.decode_lambda)
    old_policy = ba.STATE["tv_guided_vv"]
    old_links = ba.STATE["decode_visual_links"]
    old_hook = ba.STATE["qkv_hook"]
    old_stats = ba.STATE["collect_stats"]
    ba.STATE["tv_guided_vv"] = None
    ba.STATE["decode_visual_links"] = None
    ba.STATE["qkv_hook"] = None
    ba.STATE["collect_stats"] = False
    measuring = False
    scoring_hook = None
    baseline_tiles = {phase: Counter(tiles=0, tiles_skipped=0, audited_calls=0, dense_calls=0)
                      for phase in ("prefill", "decode")}
    latency_cases = []
    latency_prompt_ids = sha256()
    hf_model = model.model
    original_generate = None
    measure_latency = arm == "baseline" and latency_protocol is not None
    if measure_latency or fused_accuracy:
        original_generate = hf_model.generate
        owns_generate = "generate" in vars(hf_model)

        def generate_with_latency(**inputs):
            nonlocal measuring, scoring_hook
            if measuring:
                return original_generate(**inputs)
            ids = inputs["input_ids"][0].cpu()
            visual = visual_token_mask(ids, image_token_id=hf_model.config.image_token_id,
                                       video_token_id=hf_model.config.video_token_id)
            previous_hook = ba.STATE["qkv_hook"]
            if fused_baseline or (fused_accuracy and not visual.any()):
                scoring_hook = modelopt_triton_attention(
                    args.prefill_lambda, args.decode_lambda, inputs, inputs["max_new_tokens"],
                    sparsity_counts=baseline_tiles if fused_baseline and visual.any() else None,
                )
            try:
                output = None if latency_only else original_generate(**inputs)
            finally:
                if scoring_hook is not None:
                    ba.STATE["qkv_hook"] = previous_hook
                    scoring_hook = None
            if not measure_latency:
                return output
            measuring = True
            try:
                options = triton_options(args)
                if latency_only:
                    options["return_generation"] = True
                case = paired_guided_latency(
                    hf_model, inputs, visual, latency_protocol["fixed_new_tokens"], args.prefill_lambda,
                    args.decode_lambda, latency_protocol["baseline"], guided_first=bool(len(latency_cases) % 2),
                    **options,
                )
                if latency_only:
                    case, output = case
                    latency_prompt_ids.update(sha256(ids.numpy().tobytes()).hexdigest().encode())
                latency_cases.append(case)
            finally:
                measuring = False
            return output

        hf_model.generate = generate_with_latency

    def before_forward(module, positional, kwargs):
        if not measuring:
            for run in runs:
                run.before_forward(module, positional, kwargs)
            if scoring_hook is not None:
                ba.STATE["qkv_hook"] = scoring_hook

    hook = hf_model.register_forward_pre_hook(before_forward, with_kwargs=True) if runs else None
    ocr_scores = None
    try:
        if task == "ocrbench" and not latency_only:
            if task_config == task:
                task_config = load_task(task, task_config, task_manager)
            scorer = task_config.aggregation()["ocrbench_accuracy"]
            # The YAML loader can import a separate copy of the accumulator per scorer.
            ocr_scores = scorer.__globals__.get("OCRBench_score")
            if ocr_scores is not None:
                ocr_scores.update(dict.fromkeys(ocr_scores, 0))
        report = simple_evaluate(
            model=model, tasks=[task_config], task_manager=task_manager, batch_size=1, num_fewshot=0,
            limit=None if prepared_task is not None else args.limit, bootstrap_iters=0, log_samples=False,
            predict_only=latency_only,
            gen_kwargs="max_new_tokens=128" if task == "vizwiz_vqa_val" else None,
            cli_args=SimpleNamespace(output_path=str(side_output), process_with_media=False),
            **EVAL_SEEDS,
        )
        for run in runs:
            run.finish_prompt()
    finally:
        if hook is not None:
            hook.remove()
        if original_generate is not None:
            if owns_generate:
                hf_model.generate = original_generate
            else:
                del hf_model.generate
        ba.STATE["tv_guided_vv"] = old_policy
        ba.STATE["decode_visual_links"] = old_links
        ba.STATE["qkv_hook"] = old_hook
        ba.STATE["collect_stats"] = old_stats
    if latency_only:
        samples = report["n-samples"][task]
        if len(latency_cases) != samples["effective"] or not any(case["visual_prompt"] for case in latency_cases):
            raise RuntimeError(f"{task}: timing did not cover the expected prompts or received no images")
        return dict(latency=guided_latency_summary(latency_cases, latency_protocol), latency_cases=latency_cases,
                    prompt_sha256=latency_prompt_ids.hexdigest(), samples=samples)
    if not runs[0].counts["visual_prompts"]:
        raise RuntimeError(f"{task}: no image prompts reached BLASST")
    if arm == "random" and any(reference_masks.values()):
        raise RuntimeError(f"{task}: random arm did not evaluate every reference visual prompt")
    metrics = {key: float(value)
               for key, value in report["results"][task].items()
               if "," in key and "_stderr" not in key and isinstance(value, Real)}
    counts = {key: value for run in runs for key, value in run.counts.items()}
    if fused_baseline:
        counts.update({f"{phase}_{key}": tiles[key] for phase, tiles in baseline_tiles.items()
                       for key in ("tiles", "tiles_skipped")})
    result = dict(metrics=metrics, counts=counts, prompt_sha256=runs[0].prompt_ids.hexdigest(),
                  generation=report["configs"][task].get("generation_kwargs"),
                  samples=report["n-samples"][task])
    result["sparsity"] = {phase: counts[f"{phase}_tiles_skipped"] / counts[f"{phase}_tiles"]
                          for phase in ("prefill", "decode") if counts.get(f"{phase}_tiles")}
    if ocr_scores is not None:
        key = "ocrbench_accuracy,none"
        result["native_ocrbench_score"] = metrics[key]
        metrics[key] *= 1000 / result["samples"]["effective"]
    if measure_latency:
        if len(latency_cases) != counts["visual_prompts"] + counts["text_only_prompts"]:
            raise RuntimeError(f"{task}: timing did not cover exactly the scored prompts")
        result["latency"] = guided_latency_summary(latency_cases, latency_protocol)
        result["latency_cases"] = latency_cases
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmarks", nargs="*", metavar="BENCHMARK",
                        help="default: all nine benchmarks, or the seven any-vote benchmarks for decode-only. "
                             "MMLongBench and MileBench also work after running their prepare scripts")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--drop-percent", type=float, help="fixed visual drop percentage (default: 85)")
    parser.add_argument("--start-layer", type=int, help="first gated prefill layer (combined: 1, otherwise: 8)")
    parser.add_argument("--prefill-lambda", type=float, default=.9)
    parser.add_argument("--decode-lambda", type=float, default=.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--comparison",
                        choices=("pair-matched", "row-matched", "any-vote", "full-vv", "post-blasst-tiles", "decode-only",
                                 "combined"),
                        default="pair-matched", help="guided versus random attention comparison")
    parser.add_argument("--guided-backend", choices=("torch", "triton"), default="torch",
                        help="use Triton for both combined guided and matched random arms")
    add_guided_kernel_arguments(parser)
    tile_gate_options = parser.add_mutually_exclusive_group()
    tile_gate_options.add_argument("--prefill-tile-gate", dest="prefill_tile_vote_fraction", action="store_const",
                                   const=0., default=argparse.SUPPRESS,
                                   help="skip a tile's visual queries when BLASST dropped that tile for every text "
                                        "query tile and head in the previous layer")
    tile_gate_options.add_argument("--prefill-tile-vote-fraction", type=float, default=argparse.SUPPRESS,
                                   help="ablation: also skip tiles below this previous-layer vote fraction "
                                        "(0 to 1, where 0 equals --prefill-tile-gate)")
    parser.add_argument("--latency-tokens", type=int, help="also time baseline and guided with this fixed output length")
    parser.add_argument("--latency-only", action="store_true", help="run only the paired timing pass")
    parser.add_argument("--latency-baseline", choices=("modelopt", "modelopt-triton", "torch", "triton-row"), default="modelopt",
                        help="baseline implementation for the latency comparison")
    parser.add_argument("--tile-size", type=int, choices=(16, 32, 64, 128),
                        help="square prefill tile size for post-blasst-tiles (default: 32)")
    parser.add_argument("--limit", type=int, help="pilot size per task; MME requires full question pairs")
    parser.add_argument("--sample-seed", type=int, help="randomly sample --limit examples per task without replacement")
    parser.add_argument("--mme-pairs", type=int, help="sample this many complete MME pairs instead of --limit rows")
    parser.add_argument("--prepared-root", type=Path, default=DEFAULT_ROOT,
                        help="folder with the prepared mmlongbench/ and milebench/ data (default: ~/blasst-data)")
    parser.add_argument("--output", type=Path, help="JSON summary path (default: derived from settings in ~/blasst-results)")
    args = parser.parse_args()
    decode_only = args.comparison == "decode-only"
    combined = args.comparison == "combined"
    use_triton = args.guided_backend == "triton"
    if use_triton and not combined:
        parser.error("--guided-backend triton requires --comparison combined")
    if guided_kernel_options(args) and not use_triton:
        parser.error("guided kernel tuning options require --guided-backend triton")
    tile_gate = hasattr(args, "prefill_tile_vote_fraction")
    if tile_gate and (not use_triton or not 0 <= args.prefill_tile_vote_fraction <= 1):
        parser.error("the prefill tile gate requires Triton combined mode and a vote fraction from 0 to 1")
    if args.latency_baseline == "triton-row" and (not tile_gate or args.latency_tokens is None):
        parser.error("--latency-baseline triton-row requires --prefill-tile-gate and --latency-tokens")
    if args.latency_tokens is not None and (not use_triton or args.latency_tokens < 2):
        parser.error("--latency-tokens requires --guided-backend triton and at least two tokens")
    if args.latency_tokens is None and (args.latency_only or args.latency_baseline == "modelopt-triton"):
        parser.error("the requested latency mode requires --latency-tokens")
    if decode_only and not args.benchmarks and args.limit is None:
        args.limit = 1000
    defaults = ANY_VOTE_BENCHMARKS if decode_only else BENCHMARKS
    benchmarks = list(dict.fromkeys(args.benchmarks or defaults))
    available = {**BENCHMARKS, **PREPARED_BENCHMARKS}
    if unknown := set(benchmarks) - available.keys():
        parser.error(f"unknown benchmark(s): {', '.join(sorted(unknown))}. Choose from {', '.join(available)}")
    try:
        manifests = {name: load_manifest(name, args.prepared_root)[1]
                     for name in benchmarks if name in PREPARED_BENCHMARKS}
    except (OSError, ValueError) as error:
        parser.error(str(error))
    if any((args.latency_tokens or 0) > manifest["max_new_tokens"] for manifest in manifests.values()):
        parser.error("--latency-tokens exceeds the length reserved by the prepare script's --max-new-tokens")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    if args.sample_seed is not None and args.limit is None:
        parser.error("--sample-seed requires --limit")
    if args.mme_pairs is not None and (args.mme_pairs < 1 or "MME" not in benchmarks or args.sample_seed is None):
        parser.error("--mme-pairs requires MME, a positive pair count, and --sample-seed")
    if ("MME" in benchmarks and args.limit is not None and args.mme_pairs is None and
            (args.sample_seed is None or args.limit % 2)):
        parser.error("a limited MME run requires --sample-seed and an even --limit to preserve complete pairs")
    if not all(0 < lam <= 1 for lam in (args.prefill_lambda, args.decode_lambda)):
        parser.error("lambdas must be in (0, 1]")
    if decode_only:
        if args.start_layer is not None:
            parser.error("--comparison decode-only uses all decode layers; omit --start-layer")
    else:
        if args.start_layer is None:
            args.start_layer = 1 if combined else 8
        if args.start_layer < 1:
            parser.error("--start-layer must be positive")
    if args.comparison in ("any-vote", "decode-only", "combined"):
        if args.drop_percent is not None:
            parser.error(f"--comparison {args.comparison} derives the drop count from links; omit --drop-percent")
    elif args.drop_percent is None:
        args.drop_percent = 85.
    elif not 0 < args.drop_percent < 100:
        parser.error("--drop-percent must be in (0, 100)")
    if args.tile_size is not None and args.comparison != "post-blasst-tiles":
        parser.error("--tile-size requires --comparison post-blasst-tiles")
    args.tile_size = args.tile_size or (32 if args.comparison == "post-blasst-tiles" else ba.TILE)
    if use_triton and args.start_layer != 1:
        parser.error("the Triton combined prefill gate starts at layer 1")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")

    try:
        from lmms_eval.evaluator import _enable_reentrant_filelocks, simple_evaluate
        from lmms_eval.models.simple.qwen2_5_vl import Qwen2_5_VL
        from lmms_eval.tasks import TaskManager
    except ImportError as error:
        parser.error(f"install the benchmark dependencies listed in code/README.md ({error})")
    if use_triton:
        try:
            import triton
        except ImportError as error:
            parser.error(f"--guided-backend triton needs CUDA Triton ({error})")
    latency_protocol = None
    if args.latency_tokens is not None:
        try:
            latency_protocol = guided_latency_protocol(args.latency_tokens, args.latency_baseline,
                                                        **triton_options(args))
        except ImportError as error:
            parser.error(f"install nvidia-modelopt for the ModelOpt latency baseline ({error})")

    class BenchmarkModel(Qwen2_5_VL):
        def clean(self):
            # The evaluator normally unloads the model before grading. These tasks score locally,
            # and each arm reuses the same loaded weights.
            torch.cuda.empty_cache()

    model = BenchmarkModel(
        pretrained=args.model, device_map="cuda", batch_size=1, attn_implementation="sdpa",
        min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS, interleave_visuals=True,
    )
    if model.world_size != 1:
        parser.error("run this benchmark driver on one GPU in one process")
    config = model.model.config
    if args.start_layer is not None and args.start_layer >= config.text_config.num_hidden_layers:
        parser.error("--start-layer is outside the language model")
    model.model.set_attn_implementation({"text_config": "blasst", "vision_config": "sdpa"})
    if config.text_config._attn_implementation != "blasst":
        raise RuntimeError("Transformers did not activate BLASST for the language model")

    settings = {key: value for key, value in vars(args).items()
                if key not in ("output", "benchmarks", "comparison", "tile_size", "prepared_root")}
    if manifests:
        settings["prepared_samples"] = {name: manifest["samples_sha256"] for name, manifest in manifests.items()}
    if args.sample_seed is None:
        settings.pop("sample_seed")
    if args.mme_pairs is None:
        settings.pop("mme_pairs")
    if not use_triton:
        settings.pop("guided_backend")
    if args.latency_tokens is None:
        settings.pop("latency_tokens")
        settings.pop("latency_baseline")
    if not args.latency_only:
        settings.pop("latency_only")
    if args.comparison == "post-blasst-tiles":
        settings["tile_size"] = args.tile_size
    settings["random_control"] = {
        "pair-matched": "matched_rows_and_causal_vv_pairs",
        "row-matched": "matched_rows_only",
        "any-vote": "matched_rows_with_any_vote",
        "full-vv": "matched_rows_with_full_vv",
        "post-blasst-tiles": "matched_post_blasst_vv_tiles",
        "decode-only": "matched_decode_visual_key_counts",
        "combined": "matched_prefill_visual_rows_and_decode_visual_keys",
    }[args.comparison]
    if tile_gate:
        settings["random_control"] = "matched_prefill_visual_tile_geometry_and_decode_visual_keys"
    result = dict(settings=settings, lmms_eval_version=version("lmms_eval"),
                  transformers_version=version("transformers"), requested_benchmarks=benchmarks, benchmarks={})
    if use_triton:
        result.update(triton_version=triton.__version__,
                      arm_backends={"baseline": "torch", "guided_torch": "torch", "guided": "triton", "random": "triton"})
        if tile_gate:
            result["arm_backends"]["guided_row"] = "triton"
            result["arm_backends"].pop("guided_torch")
        if args.latency_tokens is not None and args.latency_baseline == "modelopt-triton":
            result["arm_backends"]["baseline"] = "modelopt-triton"
    if args.latency_only:
        settings.pop("random_control")
        result["arm_backends"] = {"baseline": args.latency_baseline, "guided": "triton"}
    fingerprint = sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12]
    selection = ("seeded random subset of each task split" if args.sample_seed is not None
                 else "first examples in each task split")
    result["evaluation"] = dict(num_fewshot=0, selection=selection, **EVAL_SEEDS)
    output = args.output or Path.home() / "blasst-results" / f"image-benchmarks-{fingerprint}.json"
    print(f"Output: {output}", flush=True)
    for name in benchmarks:
        task, *primary_metrics = available[name]
        manager = TaskManager(model_name="qwen2_5_vl")
        prepared_task = None
        sample_info = {}
        if args.sample_seed is not None:
            _enable_reentrant_filelocks()
            if name in manifests:
                task_config = lmms_task_config(name, args.prepared_root)
            else:
                task_config = {"task": task, "doc_to_visual": mmmu_visuals} if task == "mmmu_val" else task
            limit = 2 * args.mme_pairs if task == "mme" and args.mme_pairs is not None else args.limit
            prepared_task, indices, population = sampled_task(task, task_config, manager, limit, args.sample_seed)
            sample_info = dict(sample_indices=indices, population=population)
            if task == "mme":
                sample_info["sampling_unit"] = "complete question pairs with at least one pair per category"
            elif task == "mmbench_en_dev_static":
                sample_info["sampling_unit"] = "original questions with one option ordering each"
        elif name in manifests:
            _enable_reentrant_filelocks()
            prepared_task = keep_first(load_task(task, lmms_task_config(name, args.prepared_root), manager), args.limit)
        if name in manifests:
            sample_info.update(sample_summary(prepared_task, manifests[name]))
        if args.latency_only:
            print(f"Timing {name}", flush=True)
            row = evaluate_arm(model, args, "baseline", task, output.parent / f"{output.stem}-details" / name,
                               simple_evaluate, manager, {}, prepared_task=prepared_task,
                               latency_protocol=latency_protocol)
            result["benchmarks"][name] = dict(task=task, **sample_info, **row)
            write_json(output, result)
            print_guided_latency(row["latency"])
            continue
        results = {}
        reference_masks = {}
        if use_triton:
            arms = ("baseline", "guided_row" if tile_gate else "guided_torch", "guided", "random")
        else:
            arms = ("baseline", "guided", "random")
        for arm in arms:
            print(f"Evaluating {name} / {arm}", flush=True)
            side_output = output.parent / f"{output.stem}-details" / name / arm
            results[arm] = evaluate_arm(model, args, arm, task, side_output, simple_evaluate, manager, reference_masks,
                                        prepared_task=prepared_task, latency_protocol=latency_protocol)
            results[arm]["score"] = sum(results[arm]["metrics"][key] for key in primary_metrics)
        if len({arm["prompt_sha256"] for arm in results.values()}) != 1:
            raise RuntimeError(f"{name}: the arms did not evaluate identical tokenized prompts")
        if args.comparison == "post-blasst-tiles":
            tile_fields = ("post_blasst_vv_candidates", "post_blasst_vv_tiles_dropped")
            if any(results["guided"]["counts"][key] != results["random"]["counts"][key] for key in tile_fields):
                raise RuntimeError(f"{name}: guided and random post-BLASST tile budgets differ")
        if use_triton and results["guided"]["counts"]["dropped_rows"] != results["random"]["counts"]["dropped_rows"]:
            raise RuntimeError(f"{name}: Triton prefill row budgets differ")
        baseline = results["baseline"]["score"]
        for arm in results.values():
            arm["percent_of_baseline"] = 100 * arm["score"] / baseline if baseline else None
        guided, random = (results[arm]["score"] for arm in ("guided", "random"))
        winner = "tie" if guided == random else max(("guided", "random"), key=lambda arm: results[arm]["score"])
        counts = results["random"]["counts"]
        if args.comparison == "post-blasst-tiles" and not counts["post_blasst_vv_tiles_dropped"]:
            winner = "no comparison (zero tile drops)"
        result["benchmarks"][name] = dict(task=task, primary_metrics=primary_metrics, arms=results, winner=winner,
                                          **sample_info)
        if latency_protocol is not None:
            result["benchmarks"][name]["latency"] = results["baseline"].pop("latency")
            result["benchmarks"][name]["latency_cases"] = results["baseline"].pop("latency_cases")
        write_json(output, result)
        print(f"{name} · " + " · ".join(f"{arm} {values['score']:.4g}" for arm, values in results.items()))
        if latency_protocol is not None:
            print_guided_latency(result["benchmarks"][name]["latency"])
        for phase in ("prefill", "decode"):
            rates = {arm: values["sparsity"][phase] for arm, values in results.items() if phase in values["sparsity"]}
            if rates:
                print(f"{phase.capitalize()} sparsity (tiles skipping softmax and V) · "
                      + " · ".join(f"{arm} {rate:.2%}" for arm, rate in rates.items()))
        if use_triton:
            guided_counts = results["guided"]["counts"]
            print(f"Prefill QK tiles bypassed: guided {guided_counts['triton_prefill_qk_tiles_bypassed']:,}/"
                  f"{guided_counts['triton_prefill_qk_tiles']:,}, random {counts['triton_prefill_qk_tiles_bypassed']:,}/"
                  f"{counts['triton_prefill_qk_tiles']:,}. Matched {counts['dropped_rows']:,} dropped visual rows.")
        elif combined:
            guided_counts = results["guided"]["counts"]
            print(f"Prefill V→V: matched {counts['dropped_rows']:,} dropped rows. "
                  f"Causal pairs bypassed: guided {guided_counts['vv_pairs_bypassed']:,}, "
                  f"random {counts['vv_pairs_bypassed']:,}.")
        if decode_only or combined:
            guided_counts = results["guided"]["counts"]
            print(f"Decode T→V QK keys bypassed: guided {guided_counts['decode_visual_keys_bypassed']:,}/"
                  f"{guided_counts['decode_visual_keys']:,}, random {counts['decode_visual_keys_bypassed']:,}/"
                  f"{counts['decode_visual_keys']:,}. "
                  f"Random reassigned {counts['decode_visual_keys_reassigned']:,} visual keys on shared steps.")
            if use_triton:
                print(f"Decode visual tiles bypassed: guided {guided_counts['decode_visual_tiles_bypassed']:,}/"
                      f"{guided_counts['decode_visual_tiles']:,}, random {counts['decode_visual_tiles_bypassed']:,}/"
                      f"{counts['decode_visual_tiles']:,}.")
            print(f"Shared head-steps: all kept {counts['shared_all_kept_head_steps']:,}, "
                  f"partially kept {counts['shared_partial_head_steps']:,}, "
                  f"all dropped {counts['shared_all_dropped_head_steps']:,}, "
                  f"no visual keys {counts['shared_no_visual_keys_head_steps']:,}, "
                  f"fallback {counts['shared_fallback_head_steps']:,}.")
            partial_kept = counts["shared_partial_kept_visual_keys"]
            if partial_kept:
                fraction = counts["decode_visual_keys_reassigned"] / partial_kept
                print(f"Random changed {fraction:.2%} of retained visual keys on partially kept shared steps.")
            print(f"Unshared head-steps after EOS: guided {counts['guided_only_head_steps']:,}, "
                  f"random {counts['random_only_head_steps']:,}.")
        elif args.comparison == "post-blasst-tiles":
            baseline_counts = results["baseline"]["counts"]
            print(f"{args.tile_size}×{args.tile_size} prefill: BLASST kept "
                  f"{baseline_counts['pure_off_diagonal_vv_survivors']:,} of "
                  f"{baseline_counts['pure_off_diagonal_vv_tiles']:,} pure off-diagonal V→V tiles.")
            print(f"Guided and random each masked {counts['post_blasst_vv_tiles_dropped']:,} of "
                  f"{counts['post_blasst_vv_candidates']:,} eligible surviving V→V tiles after scoring.")
        else:
            if args.comparison == "any-vote":
                rate = counts["dropped_rows"] / counts["gateable_rows"] if counts["gateable_rows"] else 0.
                print(f"Any-vote gate dropped {counts['dropped_rows']:,} of "
                      f"{counts['gateable_rows']:,} eligible rows ({rate:.2%}).")
            if args.comparison in ("row-matched", "any-vote"):
                guided_pairs = results["guided"]["counts"]["vv_pairs_bypassed"]
                print(f"Random matched {counts['dropped_rows']:,} dropped rows. Causal V→V pairs bypassed: "
                      f"guided {guided_pairs:,}, random {counts['vv_pairs_bypassed']:,}.")
            else:
                kind = "full" if args.comparison == "full-vv" else "causal"
                print(f"Random matched {counts['dropped_rows']:,} dropped rows and "
                      f"{counts['vv_pairs_bypassed']:,} {kind} V→V pairs.")
            print(f"Reassigned {counts['dropped_rows_reassigned']:,} drops across "
                  f"{counts['gated_masks_changed']:,}/{counts['gated_masks']:,} nonempty masks.")
    if args.latency_only:
        print(f"Wrote benchmark report to {output}")
        return
    print("Benchmark | Random (% of baseline) | Guided (% of baseline) | Winner")
    for name, row in result["benchmarks"].items():
        ratios = [row["arms"][arm]["percent_of_baseline"] for arm in ("random", "guided")]
        formatted = ["—" if ratio is None else f"{ratio:.2f}%" for ratio in ratios]
        print(" | ".join([name, *formatted, row["winner"]]))
    print(f"Wrote benchmark report to {output}")


if __name__ == "__main__":
    main()
