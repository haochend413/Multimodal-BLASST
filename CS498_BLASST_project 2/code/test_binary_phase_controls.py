from argparse import Namespace
from itertools import combinations
import json
import math
from random import Random
import sys

import pytest
import torch

import attention_study as study
from binary_phase_controls import DecodeBudgets, random_prefill_gate
from post_blasst_tiles import PostBLASSTTiles
from run_image_benchmarks import DecodeRun, PrefillRun, evaluate_arm, sampled_task


@pytest.mark.parametrize("task", ["gqa", "mme", "mmbench_en_dev_static"])
def test_benchmark_sampling_keeps_media_and_scoring_rows_aligned(task):
    class Dataset(list):
        def select(self, indices):
            return Dataset(self[index] for index in indices)

        def select_columns(self, names):
            return Dataset({name: row[name] for name in names} for row in self)

    rows = [
        dict(index=i if i % 2 == 0 else 1_000_000 + i, question_id=i // 2, category=i // 6)
        for i in range(18)
    ]

    def load_task(name):
        docs = Dataset(rows)
        return {name: Namespace(config=Namespace(test_split="test"), has_test_docs=lambda: True,
                               eval_docs_no_media=docs, dataset_no_image={"test": docs},
                               dataset={"test": Dataset(dict(row, image=i) for i, row in enumerate(rows))})}

    manager = Namespace(load_task_or_group=load_task)
    prepared, indices, population = sampled_task(task, task, manager, 6, 7)
    assert indices == sampled_task(task, task, manager, 6, 7)[1]
    assert len(set(indices)) == 6
    assert [row["image"] for row in prepared.dataset["test"]] == indices
    assert prepared.dataset_no_image["test"] == [rows[i] for i in indices]
    if task == "mme":
        assert {rows[i]["category"] for i in indices} == {0, 1, 2}
        assert all((i ^ 1) in indices for i in indices)
    if task == "mmbench_en_dev_static":
        assert population == 9
        assert all(rows[i]["index"] < 1_000_000 for i in indices)


def test_random_prefill_preserves_exact_row_and_pair_budgets():
    visual_positions = [3, 4, 5, 6, 8, 9]
    ranks = {position: i for i, position in enumerate(visual_positions, 1)}
    rng = Random(10)
    guided = {i: rows for i, rows in enumerate(
        rows for count in range(7) for rows in combinations(visual_positions, count)
    )}
    random = random_prefill_gate(visual_positions, guided, rng)
    for layer, dropped in random.items():
        assert len(set(dropped)) == len(guided[layer])
        assert sum(map(ranks.get, dropped)) == sum(map(ranks.get, guided[layer]))
    assert any(set(rows) != set(guided[layer]) for layer, rows in random.items())


@pytest.mark.parametrize("comparison", ["pair-matched", "row-matched", "full-vv"])
def test_image_benchmark_random_matches_requested_budget_per_prompt_and_layer(monkeypatch, comparison):
    ba = study.ba
    monkeypatch.setitem(ba.STATE, "tv_guided_vv", None)
    monkeypatch.setitem(ba.STATE, "ln_lam", math.log(.9))
    monkeypatch.setitem(ba.STATE, "collect_stats", False)
    args = Namespace(start_layer=2, drop_percent=85, seed=7, comparison=comparison)
    config = Namespace(image_token_id=99, video_token_id=100, text_config=Namespace(num_hidden_layers=4))
    model = Namespace(config=config)
    prompts = [torch.tensor([[1, *([99] * size), 2]]) for size in (14, 22)]
    generator = torch.Generator().manual_seed(123)
    tensors = [tuple(torch.randn(1, 2, ids.shape[-1], 4, generator=generator) for _ in range(3))
               for ids in prompts]

    def run_arm(arm, masks):
        run = PrefillRun(args, arm, masks)
        traces = []
        for ids, qkv in zip(prompts, tensors):
            run.before_forward(model, (), {"input_ids": ids})
            for layer in range(config.text_config.num_hidden_layers):
                ba.blasst_attention_forward(Namespace(layer_idx=layer), *qkv, None)
                if arm == "random" and comparison == "row-matched" and layer >= args.start_layer:
                    positions = run.policy.visual.nonzero().flatten().tolist()
                    Random(f"{run.policy.drop_seed}:{layer}").shuffle(positions)
                    count = len(positions) * 85 // 100
                    assert run.policy.layers[-1]["dropped_token_positions"] == sorted(positions[:count])
            traces.append(run.policy.layers)
        run.finish_prompt()
        return run.counts, traces

    guided_masks = {}
    guided_counts, guided = run_arm("guided", guided_masks)
    random_counts, random = run_arm("random", guided_masks)
    assert not guided_masks
    assert random_counts["gated_masks"] == 4
    assert random_counts["gated_masks_changed"] > 0
    assert random_counts["dropped_rows_reassigned"] > 0
    assert random_counts["dropped_rows"] == guided_counts["dropped_rows"]
    if comparison != "row-matched":
        assert random_counts["vv_pairs_bypassed"] == guided_counts["vv_pairs_bypassed"]
    for guided_layers, random_layers in zip(guided, random):
        for guided_row, random_row in zip(guided_layers, random_layers):
            assert guided_row["visual_query_tokens_selected"] == random_row["visual_query_tokens_selected"]
            if comparison != "row-matched":
                assert guided_row["vv_pairs_bypassed"] == random_row["vv_pairs_bypassed"]
            if guided_row["layer"] < args.start_layer:
                assert random_row["dropped_token_positions"] == []
            elif comparison == "full-vv":
                visual_rows = random_row["visual_query_tokens"]
                assert random_row["vv_pairs"] == visual_rows ** 2
                assert random_row["vv_pairs_bypassed"] == visual_rows * len(random_row["dropped_token_positions"])


@pytest.mark.parametrize("comparison", ["any-vote", "combined"])
def test_image_benchmark_any_vote_uses_previous_layer_and_matches_variable_rows(monkeypatch, comparison):
    ba = study.ba
    monkeypatch.setitem(ba.STATE, "tv_guided_vv", None)
    monkeypatch.setitem(ba.STATE, "ln_lam", math.log(.9))
    monkeypatch.setitem(ba.STATE, "collect_stats", False)
    args = Namespace(comparison=comparison, start_layer=2, drop_percent=None, seed=7)
    model = Namespace(config=Namespace(image_token_id=99, video_token_id=100,
                                       text_config=Namespace(num_hidden_layers=4)))
    ids = torch.tensor([[1, 99, 99, 99, 99, 2]])
    q = torch.ones(1, 1, 6, 1)
    reference = {}
    for arm in ("baseline", "guided", "random"):
        run = PrefillRun(args, arm, reference)
        run.before_forward(model, (), {"input_ids": ids})
        for layer, voted in enumerate(([1], [1, 3], [2], [1, 2, 3, 4])):
            k = torch.zeros_like(q)
            k[..., voted, :] = 2
            ba.blasst_attention_forward(Namespace(layer_idx=layer), q, k, q, None)
        drops = [row["dropped_token_positions"] for row in run.policy.layers]
        if arm == "guided":
            assert drops == [[], [], [2, 4], [1, 3, 4]]
        if arm == "random":
            assert [len(rows) for rows in drops] == [0, 0, 2, 3]
            for layer in (2, 3):
                expected = Random(f"{run.policy.drop_seed}:{layer}:any-vote").sample(
                    [1, 2, 3, 4], len(drops[layer])
                )
                assert drops[layer] == sorted(expected)
        run.finish_prompt()
        assert run.counts["gateable_rows"] == 8
        assert run.counts["dropped_rows"] == (0 if arm == "baseline" else 5)
    assert not reference


def test_image_benchmark_decode_only_preserves_prefill_and_matches_shared_decode_steps(monkeypatch):
    ba = study.ba
    monkeypatch.setattr(ba, "TILE", 2)
    for key, value in dict(decode_visual_links=None, tv_guided_vv=None, collect_stats=False,
                           ln_lam=math.log(.9), decode_override=True, decode_lam=.1,
                           decode_enabled=True).items():
        monkeypatch.setitem(ba.STATE, key, value)
    args = Namespace(comparison="decode-only", seed=7, tile_size=2)
    model = Namespace(config=Namespace(image_token_id=99, video_token_id=100,
                                       text_config=Namespace(num_hidden_layers=1)))
    ids = torch.tensor([[1, 2, 99, 99, 99, 99, 3, 4]])
    layer = Namespace(layer_idx=0)
    q = torch.tensor([1., 0.]).view(1, 1, 1, 2).expand(1, 1, 8, 2)
    k = torch.tensor([[[[2., 0.], [2., 0.], [6., 12.], [6., 12.],
                        [0., 3.], [0., 3.], [2., 10.], [2., 10.]]]])
    decode_query = torch.tensor([[[[0., 1.]]]])
    reference = {}
    prefill_outputs = {}
    first_step = {}
    stats = {}
    for arm in ("baseline", "guided", "random"):
        run = DecodeRun(args, arm, reference)
        run.before_forward(model, (), {"input_ids": ids})
        prefill_outputs[arm], _ = ba.blasst_attention_forward(layer, q, k, k, None, scaling=1.)
        if arm != "baseline":
            for count in range(1, 3 if arm == "random" else 2):
                cache = torch.cat((k, k.new_zeros(1, 1, count, 2)), dim=2)
                output, _ = ba.blasst_attention_forward(layer, decode_query, cache, cache, None, scaling=1.)
                assert output.isfinite().all()
                if count == 1:
                    first_step[arm] = run.policy.counts["decode_visual_keys_bypassed"]
        run.finish_prompt()
        stats[arm] = run.counts
    assert not reference
    for arm in ("guided", "random"):
        torch.testing.assert_close(prefill_outputs["baseline"], prefill_outputs[arm], atol=0, rtol=0)
    assert first_step == {"guided": 2, "random": 2}
    assert stats["random"]["random_only_head_steps"] == 1
    assert stats["random"]["guided_only_head_steps"] == 0


@pytest.mark.parametrize("backend", ["torch", "triton"])
def test_combined_benchmark_evaluator_runs_both_gates_on_the_prepared_task(monkeypatch, tmp_path, backend):
    ba = study.ba
    monkeypatch.setattr(ba, "TILE", 2)
    for key in ("ln_lam", "decode_override", "decode_lam", "decode_enabled"):
        monkeypatch.setitem(ba.STATE, key, ba.STATE[key])
    args = Namespace(comparison="combined", guided_backend=backend, start_layer=1, drop_percent=None, seed=7, tile_size=2,
                     prefill_lambda=.9, decode_lambda=.9, limit=1, uniform_random=backend == "triton")
    ids = torch.tensor([[1, 2, 99, 99, 99, 99, 3, 4]])
    q = torch.ones(1, 1, 8, 1)
    k = torch.tensor([2., 2., 6., 6., 0., 0., 2., 2.]).view_as(q)

    class Model(torch.nn.Module):
        config = Namespace(image_token_id=99, video_token_id=100, text_config=Namespace(num_hidden_layers=2))

        def forward(self, input_ids):
            prefill = input_ids.shape[-1] > 1
            keys = k if prefill else torch.cat((k, k.new_zeros(1, 1, 1, 1)), dim=2)
            for layer in range(2):
                out, _ = ba.blasst_attention_forward(Namespace(layer_idx=layer),
                                                     q if prefill else q[:, :, :1], keys, keys, None)
                assert out.isfinite().all()

    prepared = Namespace(config=Namespace(generation_kwargs={"max_new_tokens": 2}))
    model = Namespace(model=Model())

    class Fused:
        def __init__(self, visual, layers, decode_tokens, prefill_lambda, decode_lambda,
                     *, audit, prefill_replay, decode_replay):
            assert audit and decode_tokens == 2 and layers == 2
            assert prefill_lambda == decode_lambda == .9
            self.prompt = len(visual)
            self.lengths = [0] * layers
            self.drops = prefill_replay if prefill_replay is not None else {0: [], 1: [2, 3]}
            self.replay = decode_replay
            self.budgets = decode_replay if decode_replay is not None else DecodeBudgets()

        def __call__(self, *, layer, phase, query, key, **kwargs):
            self.lengths[layer] = key.shape[-2]
            if phase == "decode":
                allowed = torch.ones(1, 4, dtype=torch.bool)
                columns = torch.tensor([0, 0, 1, 1])
                selected = torch.tensor([[True, False]])
                fallback = torch.tensor([False])
                if self.replay is None:
                    self.budgets.select(layer, allowed, columns, selected, fallback)
                else:
                    actual, _ = self.budgets.select_keys(layer, allowed, columns, selected, fallback)
                    assert actual.sum() == 2
            return query.transpose(1, 2)

        def audit_result(self):
            return dict(tv_guided_vv=dict(visual_query_tokens=8, visual_query_tokens_selected=6,
                                          visual_query_tokens_gateable=4, triton_prefill_qk_tiles_bypassed=1),
                        decode_visual_links=dict(decode_visual_keys=8, decode_visual_keys_bypassed=4),
                        prefill_gate=self.drops, decode_budgets=self.budgets)

    monkeypatch.setitem(sys.modules, "triton_guided", Namespace(TritonGuidedAttention=Fused))

    def evaluate(**kwargs):
        assert kwargs["tasks"] == [prepared] and kwargs["limit"] is None
        model.model(input_ids=ids)
        model.model(input_ids=ids[:, :1])
        return {"results": {"gqa": {"exact_match,none": 1}}, "configs": {"gqa": {}},
                "n-samples": {"gqa": {"effective": 1}}}

    replay = {}
    results = {
        arm: evaluate_arm(model, args, arm, "gqa", tmp_path, evaluate, None, replay, prepared_task=prepared)
        for arm in (("baseline", "guided_torch", "guided", "random", "uniform") if backend == "triton"
                    else ("baseline", "guided", "random"))
    }
    guided, random = (results[arm]["counts"] for arm in ("guided", "random"))
    assert len({result["prompt_sha256"] for result in results.values()}) == 1
    assert guided["dropped_rows"] == random["dropped_rows"] > 0
    assert guided["decode_visual_keys"] == random["decode_visual_keys"] == 8
    assert guided["decode_visual_keys_bypassed"] == random["decode_visual_keys_bypassed"]
    assert all(not masks for masks in replay.values())
    if backend == "triton":
        assert guided["triton_prefill_qk_tiles_bypassed"] == random["triton_prefill_qk_tiles_bypassed"] == 1
        assert "triton_prefill_qk_tiles_bypassed" not in results["guided_torch"]["counts"]
        uniform = results["uniform"]["counts"]
        assert all(uniform[key] == random[key] for key in ("dropped_rows", "dropped_rows_reassigned",
                                                           "decode_visual_keys_bypassed"))


@pytest.mark.parametrize("latency_only,selected_baseline", [
    (False, "modelopt"), (True, "modelopt-triton"), (False, "modelopt-triton"),
])
def test_suite_latency_generations_do_not_change_scored_prompt_counts(
    monkeypatch, tmp_path, latency_only, selected_baseline,
):
    import run_image_benchmarks as suite

    ba = study.ba
    monkeypatch.setattr(ba, "TILE", 2)
    for key in ("ln_lam", "decode_override", "decode_lam", "decode_enabled"):
        monkeypatch.setitem(ba.STATE, key, ba.STATE[key])
    calls = []
    scored_with_fused = []

    def fused_hook(**kwargs):
        scored_with_fused.append(kwargs["phase"])
        return kwargs["query"].transpose(1, 2)

    monkeypatch.setattr(suite, "modelopt_triton_attention", lambda *_: fused_hook)

    class Model(torch.nn.Module):
        config = Namespace(image_token_id=99, video_token_id=100, text_config=Namespace(num_hidden_layers=1))

        def forward(self, input_ids):
            q = torch.ones(1, 1, input_ids.shape[-1], 1)
            ba.blasst_attention_forward(Namespace(layer_idx=0), q, q, q, None)

        def generate(self, *, input_ids, max_new_tokens):
            calls.append(max_new_tokens)
            self(input_ids=input_ids)
            return max_new_tokens

    prepared = object()
    model = Namespace(model=Model())
    prompts = (torch.tensor([[1, 99, 99, 2]]), torch.tensor([[1, 99, 99, 3]]))
    order = []

    def measure(hf_model, actual, visual, tokens, prefill, decode, baseline, *, guided_first,
                return_generation=False):
        assert tuple(visual.tolist()) == (False, True, True, False)
        assert (tokens, prefill, decode, baseline) == (16, .9, .3, selected_baseline)
        assert return_generation == latency_only
        order.append(guided_first)
        for _ in range(4):
            assert hf_model.generate(input_ids=actual["input_ids"], max_new_tokens=tokens) == 16
        results = {}
        for arm, seconds in (("baseline", .4), ("guided", .2)):
            results[arm] = dict(first_token_seconds=seconds, decode_seconds=seconds,
                                generation_seconds=2 * seconds, generated_tokens=tokens)
        case = dict(visual_prompt=True, results=results)
        return (case, 16) if return_generation else case

    def evaluate(**kwargs):
        assert kwargs["predict_only"] == latency_only
        for ids in prompts:
            assert model.model.generate(input_ids=ids, max_new_tokens=1) == (16 if latency_only else 1)
        return {"results": {"gqa": {"exact_match,none": 1}}, "configs": {"gqa": {}},
                "n-samples": {"gqa": {"effective": 2}}}

    monkeypatch.setattr(suite, "paired_guided_latency", measure)
    args = Namespace(comparison="combined", guided_backend="triton", start_layer=1,
                     drop_percent=None, seed=7, tile_size=2, prefill_lambda=.9, decode_lambda=.3, limit=2,
                     latency_only=latency_only)
    result = suite.evaluate_arm(model, args, "baseline", "gqa", tmp_path, evaluate, None, {},
                                prepared_task=prepared,
                                latency_protocol=dict(fixed_new_tokens=16, baseline=selected_baseline))
    assert calls == ([16] * 4 if latency_only else [1, 16, 16, 16, 16]) * 2
    assert order == [False, True]
    assert scored_with_fused == (["prefill"] * 2 if not latency_only and selected_baseline == "modelopt-triton" else [])
    if latency_only:
        assert "metrics" not in result
    else:
        assert result["counts"]["visual_prompts"] == 2
    assert result["latency"]["requests"] == 2
    assert result["latency"]["speedup_p50"] == {"ttft": 2, "tpot": 2}
    assert "generate" not in vars(model.model)


def test_image_benchmark_post_blasst_uses_shared_survivors_and_matches_whole_tiles(monkeypatch):
    ba = study.ba
    monkeypatch.setitem(ba.STATE, "tv_guided_vv", None)
    monkeypatch.setitem(ba.STATE, "ln_lam", 0.)
    monkeypatch.setitem(ba.STATE, "collect_stats", False)
    args = Namespace(comparison="post-blasst-tiles", start_layer=1, drop_percent=50, seed=7, tile_size=2)
    model = Namespace(config=Namespace(image_token_id=99, video_token_id=100,
                                       text_config=Namespace(num_hidden_layers=3)))
    ids = torch.tensor([[1, 2, *([99] * 8), 3, 4]])
    q = torch.ones(1, 2, 12, 12)
    k = torch.zeros_like(q)
    values = torch.eye(12).expand_as(q)
    ref = {}
    totals = {}
    for arm in ("baseline", "guided", "random"):
        run = PrefillRun(args, arm, ref)
        run.before_forward(model, (), {"input_ids": ids})
        for layer in range(3):
            # The live cutoff would remove every later tile with this K. Replay
            # keeps baseline's candidate universe in the pure visual query blocks.
            key = k if arm == "baseline" or not layer else k.clone()
            if key is not k:
                key[..., :2, :] = 2
            output, _ = ba.blasst_attention_forward(Namespace(layer_idx=layer), q, key, values, None, scaling=1.)
            if layer and arm != "baseline":
                weights = output[0].transpose(0, 1)
                inspected = [(query, key_tile) for query in range(2, 5) for key_tile in range(1, query)]
                for head in weights:
                    assert sum(not head[2 * query:2 * query + 2, 2 * key_tile:2 * key_tile + 2].any()
                               for query, key_tile in inspected) == 3
                torch.testing.assert_close(weights.sum(-1), torch.ones(2, 12))
        run.finish_prompt()
        totals[arm] = run.counts
    assert not ref
    assert [counts["post_blasst_vv_candidates"] for counts in totals.values()] == [24, 24, 24]
    assert [counts["post_blasst_vv_tiles_dropped"] for counts in totals.values()] == [0, 12, 12]
    assert totals["baseline"]["pure_off_diagonal_vv_tiles"] == 24
    assert totals["baseline"]["pure_off_diagonal_vv_survivors"] == 24
    assert all(counts["vv_pairs_bypassed"] == 0 for counts in totals.values())


def test_post_blasst_tiles_protects_a_key_if_blasst_skips_the_diagonal():
    visual = torch.tensor([False, False, *([True] * 8)])
    scores = torch.zeros(1, 1, 2, 5, 2)
    baseline_skip = torch.tensor([[[False, False, False, False, True]]])
    baseline = PostBLASSTTiles(visual, 2, "baseline", 85, "test")
    baseline.start_layer(1, None, 2)
    assert torch.equal(baseline.apply(4, baseline_skip, scores), baseline_skip)
    assert baseline.counts["post_blasst_vv_candidates"] == 2

    random = PostBLASSTTiles(visual, 2, "random", 85, "test", baseline.reference)
    random.start_layer(1, None, 2)
    live_skip = torch.ones_like(baseline_skip)
    masked = random.apply(4, live_skip, scores)[0, 0]
    assert masked[0]  # Text uses the live cutoff.
    assert not masked[1]  # The shared visual anchor survives.
    assert masked[2:4].sum() == 1 and masked[4]


def test_random_decode_key_sampling_can_change_choices_across_distinct_tile_widths():
    allowed = torch.tensor([[True] * 6, [True, False, True, True, True, True], [True] * 6, [False] * 6])
    columns = torch.tensor([0, 1, 1, 2, 2, 2])
    selected = torch.tensor([[False, True, False], *([[False] * 3] * 3)])
    fallback = torch.tensor([False, True, False, False])
    guided_keys = allowed & (selected[:, columns] | fallback[:, None])
    source = DecodeBudgets()
    source.select(0, allowed, columns, selected, fallback)

    random = DecodeBudgets(Random(7), source, sample_keys=True)
    keys, used_fallback = random.select_keys(0, allowed, columns, selected, fallback)
    assert torch.equal(keys.sum(-1), guided_keys.sum(-1))
    assert (keys <= allowed).all()
    assert torch.equal(used_fallback, fallback)
    assert random.keys_reassigned == int((keys & ~guided_keys).sum()) > 0
    assert torch.equal(keys[1], guided_keys[1])
    assert random.shared_key_counts == {
        "shared_all_kept_head_steps": 1, "shared_partial_head_steps": 1,
        "shared_all_dropped_head_steps": 1, "shared_no_visual_keys_head_steps": 1,
        "shared_fallback_head_steps": 1, "shared_kept_visual_keys": 7, "shared_partial_kept_visual_keys": 2,
    }
    tail_keys, _ = random.select_keys(0, allowed, columns, selected, fallback)
    assert torch.equal(tail_keys.sum(-1), guided_keys.sum(-1))
    assert random.tail_head_steps == 4
    assert random.keys_reassigned == int((keys & ~guided_keys).sum())
    assert random.shared_key_counts["shared_kept_visual_keys"] == 7


def test_uniform_decode_spreads_the_layer_budget_evenly_over_heads():
    allowed = torch.ones((5, 10), dtype=torch.bool)
    allowed[3, 5:] = False
    allowed[4] = False
    columns = torch.arange(10) // 5
    selected = torch.tensor([[True, True], [False, False], [True, False], [False, False], [False, False]])
    fallback = torch.tensor([False, False, False, True, False])
    source = DecodeBudgets()
    source.select(0, allowed, columns, selected, fallback)
    # Guided keeps 10, 0, 5, 5, and 0 of the 35 visible keys.
    for seed in range(8):
        uniform = DecodeBudgets(Random(seed), source, sample_keys=True, uniform=True)
        keys, used_fallback = uniform.select_keys(0, allowed, columns, selected, fallback)
        counts = keys.sum(-1).tolist()
        assert sum(counts) == 20 and (keys <= allowed).all()
        assert all(count in (5, 6) for count in counts[:3]) and counts[3] in (2, 3) and counts[4] == 0
        assert not used_fallback.any()
        assert uniform.shared_key_counts["shared_kept_visual_keys"] == 20

    for chosen, expected in ((True, 35), (False, 0)):
        source = DecodeBudgets()
        source.select(0, allowed, columns, torch.full_like(selected, chosen), torch.zeros_like(fallback))
        keys, _ = DecodeBudgets(Random(1), source, sample_keys=True, uniform=True).select_keys(
            0, allowed, columns, selected, fallback)
        assert keys.sum() == expected


def test_random_decode_preserves_tiles_pairs_and_fallback_and_reports_extra_steps():
    reference = DecodeBudgets()
    allowed = torch.ones((2, 5), dtype=torch.bool)
    columns = torch.tensor([0, 1, 1, 2, 2])
    chosen = torch.tensor([[True, False, True], [False, False, False]])
    fallback = torch.tensor([False, True])
    reference.select(2, allowed, columns, chosen, fallback)
    replay = DecodeBudgets(Random(10), reference)
    for _ in range(2):
        kept, used_fallback = replay.select(2, allowed, columns, ~chosen, ~fallback)
        assert used_fallback.equal(fallback)
        assert kept[0, 0]
        assert kept[0, 1:].sum() == 1
        assert kept[1].all()
        assert (kept[:, columns] | used_fallback[:, None]).sum().item() == 8
    assert replay.tail_head_steps == 2
    full, used_fallback = replay.select(3, allowed, columns, chosen, fallback)
    assert full.all() and used_fallback.all()
    assert replay.tail_head_steps == 4


def test_phase_study_replays_budget_from_each_guided_variant(monkeypatch, tmp_path):
    args = Namespace(
        answer_protocol=study.VQAV2, model="test", demo=False, lam=.1, decode_lambda=.1,
        sample_index=0, decode_tokens=16, vqa_accuracy=True, output=tmp_path / "study.json",
        binary_mask_study=True, matched_random=True, random_seed=12, image_max_pixels=3136, max_tokens=128,
    )
    sample = {"id": "example", "benchmark": {"question_id": 1, "question_text": "Question?",
                                           "reference_answers": ["yes"] * 10}}
    seen = []

    def collect(run, *_):
        seen.append((run.token_gate, run.pipeline_decode_links))
        result = {"answer": "yes", "generated_tokens": 2}
        if run.token_gate:
            gate = run.gate_replay or {0: [], 1: [1, 4]}
            result.update(visual_positions=[1, 2, 3, 4], prefill_gate=gate,
                          tv_guided_vv={"vv_pairs_bypassed": sum(sum(row) for row in gate.values())})
        if run.pipeline_decode_links:
            assert run.decode_budgets is not None
            allowed = torch.ones(1, 2, dtype=torch.bool)
            columns = torch.tensor([0, 1])
            chosen = torch.tensor([[True, False]])
            fall = torch.tensor([False])
            run.decode_budgets.select(0, allowed, columns, chosen, fall)
            result["decode_budgets"] = run.decode_budgets
        return result

    monkeypatch.setattr(study, "collect", collect)
    monkeypatch.setattr(study, "_select_sample", lambda *_: None)
    study._run_tv_vv_sweep(args, None, [sample])
    assert seen == [(None, False), ("vv", False), (None, True), ("vv", True),
                    ("vv", False), (None, True), ("vv", True)]
    report = json.loads(args.output.read_text())
    assert report["summary"]["combined_binary_random"]["vqa_delta_vs_guided_pp"] == 0
    assert report["summary"]["prefill_binary_random"]["vv_pairs_bypassed"] == 5
    assert report["summary"]["combined_binary_random"]["random_decode_unmatched_head_steps"] == 0


def test_fixed_length_timing_separates_first_token_and_decode(monkeypatch):
    from binary_phase_controls import timed_generation

    class FakeGeneration(torch.nn.Module):
        def forward(self):
            return None

        def generate(self, input_ids, *, min_new_tokens, max_new_tokens, do_sample):
            assert min_new_tokens == max_new_tokens == 3
            assert not do_sample
            for _ in range(max_new_tokens):
                self()
            return torch.cat((input_ids, torch.ones(1, max_new_tokens, dtype=torch.long)), dim=1)

    class Inputs(dict):
        @property
        def input_ids(self):
            return self["input_ids"]

    times = iter([10, 12, 17])
    monkeypatch.setattr("binary_phase_controls.perf_counter", lambda: next(times))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: None)
    model = FakeGeneration()
    output, timing = timed_generation(model, Inputs(input_ids=torch.arange(4).unsqueeze(0)), 3)
    assert output.shape == (1, 7)
    assert timing == {"first_token_seconds": 2, "decode_seconds": 5, "generation_seconds": 7}
    assert not model._forward_pre_hooks


@pytest.mark.parametrize("baseline", ["modelopt", "modelopt-triton"])
def test_paired_latency_warms_both_backends_and_restores_audit_state(monkeypatch, baseline):
    import binary_phase_controls as controls

    prior = object()
    modelopt = object()
    monkeypatch.setitem(study.ba.STATE, "qkv_hook", prior)
    monkeypatch.setitem(study.ba.STATE, "collect_stats", True)
    factory = "modelopt_triton_attention" if baseline == "modelopt-triton" else "modelopt_attention"
    monkeypatch.setattr(controls, factory, lambda *_: modelopt)
    calls = []
    tuning = dict(autotune=True, exp2=True, kv_splits=4) if baseline == "modelopt-triton" else {}

    class Fused:
        def __init__(self, visual, layers, tokens, prefill, decode, **options):
            assert (layers, tokens, prefill, decode, options) == (28, 16, .9, .3, tuning)

    def timed(model, inputs, tokens):
        assert not study.ba.STATE["collect_stats"]
        calls.append(study.ba.STATE["qkv_hook"])
        return len(calls), dict(first_token_seconds=.1, decode_seconds=.2, generation_seconds=.3)

    monkeypatch.setitem(sys.modules, "triton_guided", Namespace(TritonGuidedAttention=Fused))
    monkeypatch.setattr(controls, "timed_generation", timed)
    model = Namespace(config=Namespace(text_config=Namespace(num_hidden_layers=28)))
    result, output = controls.paired_guided_latency(
        model, {"input_ids": torch.tensor([[1, 99]])}, torch.tensor([False, True]), 16,
        .9, .3, baseline, guided_first=True, return_generation=True, **tuning,
    )
    assert isinstance(calls[0], Fused) and isinstance(calls[2], Fused) and calls[0] is not calls[2]
    assert calls[1] is calls[3] is modelopt
    assert output == 4
    assert result["results"]["baseline"]["generated_tokens"] == 16
    assert study.ba.STATE["qkv_hook"] is prior and study.ba.STATE["collect_stats"]


def test_kernel_latency_replays_the_same_tensors_and_times_each_pass(monkeypatch):
    import binary_phase_controls as controls

    prior = object()
    monkeypatch.setitem(study.ba.STATE, "qkv_hook", prior)
    calls = {"blasst": [], "guided": []}
    monkeypatch.setattr(controls, "modelopt_triton_attention",
                        lambda *_: lambda **call: calls["blasst"].append(call["query"]))

    class Guided:
        def __init__(self, visual, layers, tokens, prefill, decode, **options):
            assert (layers, tokens, options) == (2, 3, dict(megakernel=True))
            self.ready = False

        def _initialize(self, query):
            self.ready = query == (0, 0)

        def __call__(self, **call):
            assert self.ready
            self._initialize(None)
            assert self.ready
            calls["guided"].append(call["query"])

    def timed(launches):
        for launch in launches:
            launch()
        return len(launches), len(calls["guided"]) != 8

    class Model:
        config = Namespace(text_config=Namespace(num_hidden_layers=2))

        def generate(self, input_ids, *, min_new_tokens, max_new_tokens, do_sample):
            for step in range(max_new_tokens):
                for layer in range(2):
                    study.ba.STATE["qkv_hook"](layer=layer, query=(step, layer))
            return "generated"

    monkeypatch.setitem(sys.modules, "triton_guided", Namespace(TritonGuidedAttention=Guided))
    monkeypatch.setattr(controls, "queued_gpu_seconds", timed)
    case, output = controls.paired_kernel_latency(
        Model(), {"input_ids": torch.tensor([[1, 99]])}, torch.tensor([False, True]), 3, .9, .3, "modelopt-triton",
        guided_first=True, return_generation=True, megakernel=True,
    )
    order = [(step, layer) for step in range(3) for layer in range(2)]
    assert calls == {"blasst": order * 3, "guided": order * 2}
    assert output == "generated" and study.ba.STATE["qkv_hook"] is prior
    assert case["results"]["guided"] == dict(first_token_seconds=2, decode_seconds=4, generation_seconds=6,
                                             generated_tokens=3, unqueued_passes=1)


def test_modelopt_triton_adapter_preserves_cache_layout_and_phase_thresholds(monkeypatch):
    from binary_phase_controls import modelopt_triton_attention

    calls = []

    def attention(q, k, v, start, q_length, rows, **kwargs):
        assert int(start) == 0 and int(q_length) == rows == q.shape[0]
        assert k.shape == v.shape and k.shape[1] == 2 and q.shape[1] == 4
        assert int(kwargs["b_seq_len_k"]) == kwargs["max_input_len_k"] == k.shape[0]
        assert kwargs["softmax_scale"] == .125
        calls.append((k.data_ptr(), kwargs["is_causal"], kwargs["skip_softmax_threshold"]))
        return q

    path = "modelopt.torch.kernels.common.attention.triton_fa"
    monkeypatch.setitem(sys.modules, path, Namespace(attention=attention))
    ids = torch.arange(5).unsqueeze(0)
    hook = modelopt_triton_attention(.9, .3, dict(input_ids=ids, attention_mask=torch.ones_like(ids)), 3)
    for phase, rows, keys, threshold in (("prefill", 5, 5, .9), ("decode", 1, 6, .3)):
        query = torch.zeros(1, 4, rows, 64)
        key = torch.zeros(1, 2, keys, 64)
        output = hook(phase=phase, query=query, key=key, value=key.clone(), attention_mask=None, scaling=.125)
        assert output.shape == (1, rows, 4, 64)
        assert calls[-1] == (key.data_ptr(), phase == "prefill", threshold)
    with pytest.raises(ValueError, match="unpadded"):
        modelopt_triton_attention(.9, .3, dict(input_ids=ids, attention_mask=torch.zeros_like(ids)), 3)


def test_prefill_drop_sweep_pairs_each_rate_and_scores_baseline(monkeypatch, tmp_path, capsys):
    args = Namespace(
        answer_protocol=study.VQAV2, model="test", demo=False, lam=.1, decode_lambda=.1,
        sample_index=0, decode_tokens=16, vqa_accuracy=True, output=tmp_path / "sweep.json",
        prefill_vv_drop_sweep=[99.9, 25.0], random_seed=12, image_max_pixels=3136, max_tokens=128,
    )
    sample = {"id": "example", "benchmark": {"question_id": 1, "question_text": "Question?",
                                           "reference_answers": ["yes"] * 10}}
    seen = []

    def collect(run, *_):
        assert run.token_gate == "vv" and not run.decode_visual_links
        seen.append((run.token_drop_percent, run.random_drop))
        dropped = int(run.token_drop_percent * 4 / 100)
        answer = "no" if run.token_drop_percent == 99.9 and run.random_drop else "yes"
        return {"answer": answer, "generated_tokens": 2, "tv_guided_vv": {
            "visual_query_tokens_gateable": 4, "visual_query_tokens": 8, "visual_query_tokens_selected": 8 - dropped,
            "vv_pairs": 20, "vv_pairs_bypassed": dropped * 2, "layers": [],
        }}

    monkeypatch.setattr(study, "collect", collect)
    monkeypatch.setattr(study, "_select_sample", lambda *_: None)
    study._run_tv_vv_sweep(args, None, [sample])
    assert seen == [(0, True), (99.9, False), (99.9, True), (25.0, False), (25.0, True)]
    report = json.loads(args.output.read_text())
    assert report["summary"]["baseline"]["prefill_visual_row_drop_pct"] == 0
    assert report["summary"]["prefill_drop_99.9"]["prefill_visual_row_drop_pct"] == 75
    assert report["summary"]["prefill_drop_99.9_random"]["prefill_vv_qk_bypass_pct"] == 30
    assert report["summary"]["prefill_drop_25_random"]["vqa_delta_vs_guided_pp"] == 0
    terminal = capsys.readouterr().out
    assert "vs baseline: wins 0 / losses 0 / ties 1" in terminal
    assert "vs baseline: wins 0 / losses 1 / ties 0" in terminal
    assert "vs prefill_drop_99.9: wins 0 / losses 1 / ties 0" in terminal


def test_prefill_co_design_cli_sweeps_lambdas_and_supports_highest_drop(monkeypatch, tmp_path):
    manifest, output = tmp_path / "manifest.json", tmp_path / "sweep.json"
    sample = {"id": "example", "benchmark": {"name": "VQA v2", "question_id": 1, "question_text": "Question?",
                                           "reference_answers": ["yes"] * 10}}
    manifest.write_text(json.dumps({"schema": "blasst-benchmark-manifest-v1", "samples": [sample]}))
    seen = []

    def collect(run, *_):
        seen.append((run.lam, run.decode_lambda, run.token_drop_percent,
                     run.random_drop, run.prefill_vv_drop_highest, run.prefill_tile_size,
                     run.prefill_vv_start_layer))
        return {"answer": "yes", "generated_tokens": 2, "tv_guided_vv": {
            "vv_pairs": 20, "vv_pairs_bypassed": int(20 * run.token_drop_percent / 100), "layers": [],
        }}

    monkeypatch.setattr(study, "collect", collect)
    monkeypatch.setattr(study, "_select_sample", lambda *_: None)
    monkeypatch.setattr(study.torch.cuda, "is_available", lambda: True)
    common = [
        "attention_study.py", "--manifest", str(manifest), "--decode-lambda", "0.1",
        "--vqa-shards", "1", "--vqa-shard-index", "0",
    ]
    monkeypatch.setattr(sys, "argv", common + [
        "--output", str(output), "--prefill-vv-drop-sweep", "5,80", "--prefill-vv-lambda-sweep", "0.05,0.2",
        "--prefill-tile-size", "256",
    ])
    study.main()
    study.main()  # Completed child checkpoints are reusable by the sweep.
    assert seen == [(lam, .1, drop, random, False, 256, None) for lam in (.05, .2)
                    for drop, random in ((0, True), (5, False), (5, True), (80, False), (80, True))]
    report = json.loads(output.read_text())
    assert report["prefill_vv_drop_sweep"] == [5, 80]
    assert report["prefill_vv_drop_order"] == "lowest"
    assert (report["prefill_tile_size"], report["decode_tile_size"]) == (256, 128)
    assert set(report["summary"]) == {"0.05", "0.2"}
    for lam, filename in report["reports"].items():
        child = json.loads((tmp_path / filename).read_text())
        assert child["blasst_lambda"] == float(lam)
        assert child["tile_size"] == 256
        assert child["prefill_vv_drop_sweep"] == [5, 80]
        assert child["summary"] == report["summary"][lam]

    seen.clear()
    reverse_output = tmp_path / "highest.json"
    monkeypatch.setattr(sys, "argv", common + [
        "--output", str(reverse_output), "--lambda", "0.1",
        "--prefill-vv-drop-sweep", "5,80", "--prefill-vv-drop-highest",
    ])
    study.main()
    assert seen == [(.1, .1, drop, random, True, None, None)
                    for drop, random in ((0, True), (5, False), (5, True), (80, False), (80, True))]
    highest = json.loads(reverse_output.read_text())
    assert highest["prefill_vv_drop_order"] == "highest"
    assert highest["tile_size"] == 128
    assert highest["variant_labels"]["prefill_drop_80"] == "Highest T→V frequency drop 80%"

    seen.clear()
    monkeypatch.setenv("HOME", str(tmp_path))
    late_args = common + [
        "--lambda", "0.9",
        "--prefill-vv-drop-sweep", "80", "--prefill-vv-start-layer", "14",
    ]
    monkeypatch.setattr(sys, "argv", late_args + ["--random-seed", "7"])
    study.main()
    study.main()
    assert seen == [(.9, .1, drop, random, False, None, 14)
                    for drop, random in ((0, True), (80, False), (80, True))]
    output_dir = tmp_path / "blasst-results"
    (late_output,) = output_dir.glob(
        "vqav2-n1-from0-prefill-vv-drop80-layer14-seed7-lambda0.9-decode0.1-shard0-of-1-*.json"
    )
    late = json.loads(late_output.read_text())
    assert late["prefill_vv_start_layer"] == 14
    assert set(late["summary"]) == {"baseline", "prefill_drop_80", "prefill_drop_80_random"}
    monkeypatch.setattr(sys, "argv", late_args + ["--random-seed", "8"])
    study.main()
    assert len(list(output_dir.glob("*.json"))) == 2


def test_decode_drop_sweep_pairs_each_rate_and_reports_realized_budget(monkeypatch, tmp_path):
    manifest, output = tmp_path / "manifest.json", tmp_path / "sweep.json"
    sample = {"id": "example", "benchmark": {"name": "VQA v2", "question_id": 1, "question_text": "Question?",
                                           "reference_answers": ["yes"] * 10}}
    manifest.write_text(json.dumps({"schema": "blasst-benchmark-manifest-v1", "samples": [sample]}))
    seen = []

    def collect(run, *_):
        assert run.token_gate is None and run.decode_visual_link_study
        seen.append((run.decode_drop_percent, run.random_decode_drop))
        result = {"answer": "yes", "generated_tokens": 2}
        assert run.decode_visual_links == (run.decode_drop_percent is not None)
        if run.decode_visual_links:
            assert run.extend_decode_links
            result["decode_visual_links"] = {
                "decode_visual_keys": 101, "decode_visual_keys_bypassed": int(run.decode_drop_percent * 101 / 100)
            }
        return result

    monkeypatch.setattr(study, "collect", collect)
    monkeypatch.setattr(study, "_select_sample", lambda *_: None)
    monkeypatch.setattr(study.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(sys, "argv", [
        "attention_study.py", "--manifest", str(manifest), "--output", str(output),
        "--lambda", "0.1", "--decode-tv-drop-sweep", "5,99.9", "--vqa-shards", "1", "--vqa-shard-index", "0",
    ])
    study.main()
    study.main()  # Resume a completed shard without collecting any more variants.
    assert seen == [(None, False), (5, False), (5, True), (99.9, False), (99.9, True)]

    report = json.loads(output.read_text())
    assert report["decode_tv_drop_sweep"] == [5, 99.9]
    assert report["summary"]["decode_drop_99.9"]["decode_visual_key_drop_pct"] == 100 * 100 / 101
    assert report["summary"]["decode_drop_99.9_random"]["vqa_delta_vs_guided_pp"] == 0
