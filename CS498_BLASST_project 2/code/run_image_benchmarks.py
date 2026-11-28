"""Evaluate standard BLASST, guided V→V gating, and random V→V gating with lmms-eval."""
from __future__ import annotations

import argparse
from array import array
from collections import Counter
from hashlib import sha256
from importlib.metadata import version
import json
from numbers import Real
from pathlib import Path
from random import Random
from types import SimpleNamespace

import torch

import blasst_attn as ba
from attention_study import visual_token_mask
from binary_phase_controls import random_prefill_gate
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


def mmmu_visuals(doc):
    """Adapt MMMU's keyword-only image option to lmms-eval's visual callback."""
    from lmms_eval.tasks.mmmu.utils import mmmu_doc_to_visual

    return mmmu_doc_to_visual(doc)


class PrefillRun:
    def __init__(self, args, arm, guided_masks):
        self.args = args
        self.arm = arm
        self.guided_masks = guided_masks
        self.policy = None
        self.prompt_ids = sha256()
        self.counts = Counter(visual_prompts=0, text_only_prompts=0, vv_pairs=0, vv_pairs_bypassed=0,
                              gateable_rows=0, dropped_rows=0)
        if arm == "random":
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
            if self.arm == "random":
                guided_rows, guided_pairs = self.guided_layers[row["layer"]]
                dropped = row["dropped_token_positions"]
                if len(dropped) != len(guided_rows) or row["vv_pairs_bypassed"] != guided_pairs:
                    raise RuntimeError(f"Unmatched random budget at visual prompt {self.counts['visual_prompts']}, "
                                       f"layer {row['layer']}")
                if guided_rows:
                    reassigned = len(set(dropped).difference(guided_rows))
                    self.counts["dropped_rows_reassigned"] += reassigned
                    self.counts["gated_masks"] += 1
                    self.counts["gated_masks_changed"] += reassigned > 0
        if self.arm == "guided":
            self.guided_masks[self.counts["visual_prompts"]] = self.prompt_key, {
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
        replay = None
        if self.arm == "random":
            guided_key, self.guided_layers = self.guided_masks.pop(prompt_number, (None, None))
            if guided_key != prompt_key:
                raise RuntimeError(f"Random arm did not receive the same visual prompt {prompt_number} as guided")
            replay = random_prefill_gate(
                visual.nonzero().flatten().tolist(),
                {layer: dropped for layer, (dropped, _) in self.guided_layers.items()},
                Random(f"{drop_seed}:matched-vv"),
            )
        self.policy = TVGuidedVV(
            visual, ba.TILE, None, token_gate="vv", start_layer=self.args.start_layer,
            token_drop_percent=0 if self.arm == "baseline" else self.args.drop_percent,
            random_drop=self.arm != "guided", drop_seed=drop_seed, replay=replay,
        )
        ba.STATE["tv_guided_vv"] = self.policy


def evaluate_arm(model, args, arm, task, side_output, simple_evaluate, task_manager, guided_masks):
    run = PrefillRun(args, arm, guided_masks)
    ba.set_threshold(args.prefill_lambda)
    ba.set_decode_threshold(args.decode_lambda)
    old_policy = ba.STATE["tv_guided_vv"]
    old_stats = ba.STATE["collect_stats"]
    ba.STATE["tv_guided_vv"] = None
    ba.STATE["collect_stats"] = False
    hook = model.model.register_forward_pre_hook(run.before_forward, with_kwargs=True)
    try:
        # lmms-eval 0.7.4 passes its prompt options positionally to visual callbacks with two parameters.
        task_config = {"task": task, "doc_to_visual": mmmu_visuals} if task == "mmmu_val" else task
        report = simple_evaluate(
            model=model, tasks=[task_config], task_manager=task_manager, batch_size=1, num_fewshot=0,
            limit=args.limit, bootstrap_iters=0, log_samples=False,
            gen_kwargs="max_new_tokens=128" if task == "vizwiz_vqa_val" else None,
            cli_args=SimpleNamespace(output_path=str(side_output), process_with_media=False),
        )
        run.finish_prompt()
    finally:
        hook.remove()
        ba.STATE["tv_guided_vv"] = old_policy
        ba.STATE["collect_stats"] = old_stats
    if not run.counts["visual_prompts"]:
        raise RuntimeError(f"{task}: no image prompts reached BLASST")
    if arm == "random" and guided_masks:
        raise RuntimeError(f"{task}: random arm did not replay every guided visual prompt")
    metrics = {key: float(value)
               for key, value in report["results"][task].items()
               if "," in key and "_stderr" not in key and isinstance(value, Real)}
    return dict(metrics=metrics, counts=dict(run.counts), prompt_sha256=run.prompt_ids.hexdigest(),
                generation=report["configs"][task].get("generation_kwargs"),
                samples=report["n-samples"][task])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("benchmarks", nargs="*", metavar="BENCHMARK", help="default: all nine benchmarks")
    parser.add_argument("--model", default="Qwen/Qwen2.5-VL-7B-Instruct")
    parser.add_argument("--drop-percent", type=float, default=85)
    parser.add_argument("--start-layer", type=int, default=8)
    parser.add_argument("--prefill-lambda", type=float, default=.9)
    parser.add_argument("--decode-lambda", type=float, default=.1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--limit", type=int, help="pilot size per task; MME requires full question pairs")
    parser.add_argument("--output", type=Path, help="JSON summary path (default: derived from settings in ~/blasst-results)")
    args = parser.parse_args()
    benchmarks = list(dict.fromkeys(args.benchmarks or BENCHMARKS))
    if unknown := set(benchmarks) - BENCHMARKS.keys():
        parser.error(f"unknown benchmark(s): {', '.join(sorted(unknown))}. Choose from {', '.join(BENCHMARKS)}")
    if args.limit is not None and (args.limit < 1 or "MME" in benchmarks):
        parser.error("--limit must be positive and requires a selection without MME, whose scoring uses complete pairs")
    if (args.start_layer < 1 or not 0 < args.drop_percent < 100
            or not all(0 < lam <= 1 for lam in (args.prefill_lambda, args.decode_lambda))):
        parser.error("use a positive start layer, drop percentage in (0, 100), and lambdas in (0, 1]")
    if not torch.cuda.is_available():
        parser.error("a CUDA GPU is required")

    try:
        from lmms_eval.evaluator import simple_evaluate
        from lmms_eval.models.simple.qwen2_5_vl import Qwen2_5_VL
        from lmms_eval.tasks import TaskManager
    except ImportError as error:
        parser.error(f"install the benchmark dependencies listed in code/README.md ({error})")

    class BenchmarkModel(Qwen2_5_VL):
        def clean(self):
            # The evaluator normally unloads the model before grading. These tasks score locally,
            # and each arm reuses the same loaded weights.
            torch.cuda.empty_cache()

    model = BenchmarkModel(
        pretrained=args.model, device_map="cuda", batch_size=1, attn_implementation="sdpa",
        min_pixels=4 * 28 * 28, max_pixels=1280 * 28 * 28, interleave_visuals=True,
    )
    if model.world_size != 1:
        parser.error("run this benchmark driver on one GPU in one process")
    config = model.model.config
    if args.start_layer >= config.text_config.num_hidden_layers:
        parser.error("--start-layer is outside the language model")
    model.model.set_attn_implementation({"text_config": "blasst", "vision_config": "sdpa"})
    if config.text_config._attn_implementation != "blasst":
        raise RuntimeError("Transformers did not activate BLASST for the language model")

    settings = {key: value for key, value in vars(args).items() if key not in ("output", "benchmarks")}
    settings["random_control"] = "matched_rows_and_causal_vv_pairs"
    result = dict(settings=settings, lmms_eval_version=version("lmms_eval"),
                  transformers_version=version("transformers"), requested_benchmarks=benchmarks, benchmarks={})
    fingerprint = sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()[:12]
    output = args.output or Path.home() / "blasst-results" / f"image-benchmarks-{fingerprint}.json"
    print(f"Output: {output}", flush=True)
    for name in benchmarks:
        task, *primary_metrics = BENCHMARKS[name]
        manager = TaskManager(model_name="qwen2_5_vl")
        results = {}
        guided_masks = {}
        for arm in ("baseline", "guided", "random"):
            print(f"Evaluating {name} / {arm}", flush=True)
            side_output = output.parent / f"{output.stem}-details" / name / arm
            results[arm] = evaluate_arm(model, args, arm, task, side_output, simple_evaluate, manager, guided_masks)
            results[arm]["score"] = sum(results[arm]["metrics"][key] for key in primary_metrics)
        if len({arm["prompt_sha256"] for arm in results.values()}) != 1:
            raise RuntimeError(f"{name}: the three arms did not evaluate identical tokenized prompts")
        baseline = results["baseline"]["score"]
        for arm in results.values():
            arm["percent_of_baseline"] = 100 * arm["score"] / baseline if baseline else None
        guided, random = (results[arm]["score"] for arm in ("guided", "random"))
        winner = "tie" if guided == random else max(("guided", "random"), key=lambda arm: results[arm]["score"])
        result["benchmarks"][name] = dict(task=task, primary_metrics=primary_metrics, arms=results, winner=winner)
        write_json(output, result)
        print(f"{name} · " + " · ".join(f"{arm} {values['score']:.4g}" for arm, values in results.items()))
        counts = results["random"]["counts"]
        print(f"Random matched {counts['dropped_rows']:,} dropped rows and "
              f"{counts['vv_pairs_bypassed']:,} causal V→V pairs. "
              f"Reassigned {counts['dropped_rows_reassigned']:,} drops across "
              f"{counts['gated_masks_changed']:,}/{counts['gated_masks']:,} nonempty masks.")
    print("Benchmark | Random (% of baseline) | Guided (% of baseline) | Winner")
    for name, row in result["benchmarks"].items():
        ratios = [row["arms"][arm]["percent_of_baseline"] for arm in ("random", "guided")]
        formatted = ["—" if ratio is None else f"{ratio:.2f}%" for ratio in ratios]
        print(" | ".join([name, *formatted, row["winner"]]))
    print(f"Wrote benchmark report to {output}")


if __name__ == "__main__":
    main()
