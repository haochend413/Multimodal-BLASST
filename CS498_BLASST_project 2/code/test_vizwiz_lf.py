"""Exercise the long-answer manifest protocol and paired report."""
import json
import importlib.metadata
import sys
from types import SimpleNamespace

import pytest
import torch

import attention_study
from answer_benchmarks import VIZWIZ_LF, rouge_l


def test_rouge_l_uses_word_order():
    assert rouge_l("The light is red.", ["The light is red."]) == 100
    assert rouge_l("", ["The light is red."]) == 0
    assert rouge_l("RED light", ["light red"]) == 50


@pytest.mark.parametrize("combined", [False, True])
def test_vizwiz_lf_matched_random_runs_three_arms_and_checkpoints(tmp_path, monkeypatch, combined):
    answer = "There is a red light ahead."
    image = tmp_path / "image.jpg"
    image.touch()
    manifest, output = tmp_path / "manifest.json", tmp_path / "report.json"
    sample = dict(id="1", image=str(image), text_before="", question="What is shown?",
                  benchmark=dict(name="VizWiz-LF", question_id=1, question_text="What is shown?",
                                 reference_answers=[answer]))
    samples = [sample]
    if combined:
        samples.extend(dict(sample, id=str(i), benchmark=dict(sample["benchmark"], question_id=i))
                       for i in (2, 3))
    manifest.write_text(json.dumps(dict(schema="blasst-benchmark-manifest-v1", samples=samples)))
    mode = (["--binary-mask-study", "--combined-only", "--sample-count", "1", "--sample-seed", "7"] if combined
            else ["--decode-key-match-study", "--decode-start-layer", "14"])
    monkeypatch.setattr(sys, "argv", [
        "attention_study.py", "--benchmark", "vizwiz-lf", "--manifest", str(manifest),
        *mode, "--lambda", "0.9", "--decode-lambda", "0.3",
        "--random-seed", "7", "--vqa-shards", "1", "--vqa-shard-index", "0", "--output", str(output),
    ])
    monkeypatch.setattr(attention_study.torch.cuda, "is_available", lambda: True)
    visited = []

    def collect(args, *_):
        assert (args.lam, args.decode_lambda) == (0.9, 0.3)
        assert args.decode_start_layer == (None if combined else 14)
        assert args.decode_tokens == 128
        assert args.question == f"What is shown?\n{VIZWIZ_LF.instruction}"
        budgets = args.decode_budgets
        visited.append((args.token_gate, args.pipeline_decode_links, budgets.sample_keys if budgets else None))
        result = dict(answer=answer, generated_tokens=30)
        if args.token_gate:
            if args.gate_replay is not None:
                assert args.gate_replay.keys() == {1}
                assert len(set(args.gate_replay[1])) == 1
                assert set(args.gate_replay[1]) <= {1, 2, 3}
            result.update(visual_positions=[1, 2, 3], prefill_gate={1: [1]})
        if budgets:
            allowed = torch.tensor([[True, True, True]])
            columns = torch.tensor([0, 1, 1])
            selected = torch.tensor([[True, False]])
            fallback = torch.tensor([False])
            if budgets.sample_keys:
                keys, _ = budgets.select_keys(0, allowed, columns, selected, fallback)
                assert keys.sum() == 1
            else:
                budgets.select(0, allowed, columns, selected, fallback)
            result.update(decode_budgets=budgets,
                          decode_visual_links=dict(decode_visual_keys=3, decode_visual_keys_bypassed=2))
        return result

    monkeypatch.setattr(attention_study, "collect", collect)
    attention_study.main()
    attention_study.main()
    report = json.loads(output.read_text())
    gate = "vv" if combined else None
    assert visited == [(None, False, None), (gate, True, False), (gate, True, True)]
    random_arm = "combined_binary_random" if combined else "decode_binary_random"
    if combined:
        assert report["combined_only"]
        assert report["sample_seed"] == 7
        assert [case["question_id"] for case in report["cases"]] == [3]
        assert report["random_prefill_budget"] == "visual_query_rows"
        assert report["random_decode_budget"] == "visual_keys"
        assert set(report["summary"]) == {"baseline", "combined_binary", random_arm}
    else:
        assert report["decode_key_match_study"]
        assert report["decode_start_layer"] == 14
    assert report["answer_metric"] == "ROUGE-L F1"
    assert report["summary"][random_arm]["decode_visual_key_drop_pct"] == pytest.approx(200 / 3)
    assert report["summary"][random_arm]["shared_partial_head_steps"] == 1
    assert report["summary"][random_arm]["mean_decode_steps"] == 29


@pytest.mark.parametrize("backend", ["torch", "triton"])
def test_vizwiz_lf_combined_timing_only_runs_guided_and_modelopt(tmp_path, monkeypatch, backend):
    image = tmp_path / "image.jpg"
    image.touch()
    manifest, output = tmp_path / "manifest.json", tmp_path / "timing.json"
    samples = [
        dict(id=str(i), image=str(image), text_before="", question="What is shown?",
             benchmark=dict(name="VizWiz-LF", question_id=i, question_text="What is shown?",
                            reference_answers=["A red light."]))
        for i in (1, 2)
    ]
    manifest.write_text(json.dumps(dict(schema="blasst-benchmark-manifest-v1", samples=samples)))
    monkeypatch.setattr(sys, "argv", [
        "attention_study.py", "--benchmark", "vizwiz-lf", "--manifest", str(manifest),
        "--binary-mask-study", "--combined-only", "--time-modelopt", "--decode-tokens", "3",
        "--guided-backend", backend,
        "--lambda", "0.9", "--decode-lambda", "0.9", "--output", str(output),
    ])
    monkeypatch.setattr(attention_study.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(attention_study.torch.cuda, "get_device_name", lambda: "test GPU")
    monkeypatch.setattr(importlib.metadata, "version", lambda _: "test")
    monkeypatch.setattr(attention_study, "modelopt_attention", lambda *_: None)
    if backend == "triton":
        monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="test"))
    visited = []

    def collect(args, *_):
        assert not args.matched_random and args.decode_budgets is None
        assert args.guided_backend == backend
        assert (args.token_gate, args.pipeline_decode_links) == (
            (None, False) if args.use_modelopt else ("vv", True)
        )
        visited.append((args.sample_index, args.use_modelopt))
        ttft, decode = (4, 12) if args.use_modelopt else (2, 4)
        return dict(prompt_tokens=20, generated_tokens=3,
                    timing=dict(first_token_seconds=ttft, decode_seconds=decode, generation_seconds=ttft + decode))

    monkeypatch.setattr(attention_study, "collect", collect)
    attention_study.main()
    report = json.loads(output.read_text())
    expected = [(0, True), (0, False), (0, True), (0, False)]
    if backend == "triton":
        expected += [(1, False), (1, True)]
        assert report["timing"]["guided_backend"] == "triton"
        assert report["timing"]["warmup_requests_per_variant"] == 2
    assert visited == expected + [(1, False), (1, True)]
    assert set(report["latency"]) == {"modelopt_simulator", "combined_binary"}
    assert len(report["cases"]) == 2
    assert report["latency"]["combined_binary"]["tpot_seconds_p95"] == 2
    assert report["speedup_vs_modelopt"] == {"ttft_p50": 2, "tpot_p50": 3}


def test_vizwiz_lf_modelopt_triton_timing_only_uses_seeded_manifest(tmp_path, monkeypatch):
    from random import Random

    image = tmp_path / "image.jpg"
    image.touch()
    manifest, output = tmp_path / "manifest.json", tmp_path / "timing.json"
    samples = [
        dict(id=str(i), image=str(image), text_before="", question="What is shown?",
             benchmark=dict(name="VizWiz-LF", question_id=i, question_text="What is shown?",
                            reference_answers=["A red light."]))
        for i in range(1, 6)
    ]
    manifest.write_text(json.dumps(dict(schema="blasst-benchmark-manifest-v1", samples=samples)))
    monkeypatch.setattr(sys, "argv", [
        "attention_study.py", "--benchmark", "vizwiz-lf", "--manifest", str(manifest),
        "--binary-mask-study", "--combined-only", "--guided-backend", "triton", "--latency-only",
        "--latency-tokens", "16", "--latency-baseline", "modelopt-triton", "--sample-count", "2",
        "--sample-seed", "7", "--lambda", "0.9", "--decode-lambda", "0.3",
        "--guided-autotune", "--guided-exp2", "--guided-kv-splits", "4",
        "--vqa-shards", "1", "--vqa-shard-index", "0", "--output", str(output),
    ])
    monkeypatch.setattr(attention_study.torch.cuda, "is_available", lambda: True)
    def protocol(tokens, baseline, **options):
        return dict(fixed_new_tokens=tokens, baseline=baseline, guided_kernel=options)

    monkeypatch.setattr(attention_study, "guided_latency_protocol", protocol)
    visited = []

    def collect(args, _, benchmark, sample_id):
        assert args.latency_only and not args.matched_random
        assert args.latency_baseline == "modelopt-triton"
        assert args.question == benchmark["question_text"] + "\n" + VIZWIZ_LF.instruction
        visited.append(sample_id)
        results = {arm: dict(first_token_seconds=seconds, decode_seconds=seconds, generation_seconds=2 * seconds,
                             generated_tokens=args.latency_tokens)
                   for arm, seconds in (("baseline", .4), ("guided", .2))}
        return dict(latency=dict(prompt_tokens=20, visual_prompt=True, results=results))

    monkeypatch.setattr(attention_study, "collect", collect)
    attention_study.main()
    report = json.loads(output.read_text())
    Random(7).shuffle(samples)
    assert visited == [sample["id"] for sample in samples[:2]]
    assert report["latency"]["speedup_p50"] == {"ttft": 2, "tpot": 2}
    assert report["latency"]["protocol"]["guided_kernel"] == dict(autotune=True, exp2=True, kv_splits=4)
    assert "summary" not in report
    attention_study.main()
    assert len(visited) == 2


@pytest.mark.parametrize("measure_latency,skip_torch", [(False, False), (True, False), (True, True)])
def test_vizwiz_lf_triton_accuracy_uses_fused_budgets_and_only_compares_shared_prefixes(tmp_path, monkeypatch,
                                                                                     measure_latency, skip_torch):
    image = tmp_path / "image.jpg"
    image.touch()
    manifest, output = tmp_path / "manifest.json", tmp_path / "accuracy.json"
    sample = dict(id="1", image=str(image), text_before="", question="What is shown?",
                  benchmark=dict(name="VizWiz-LF", question_id=1, question_text="What is shown?",
                                 reference_answers=["A red light."]))
    manifest.write_text(json.dumps(dict(schema="blasst-benchmark-manifest-v1", samples=[sample])))
    monkeypatch.setattr(sys, "argv", [
        "attention_study.py", "--benchmark", "vizwiz-lf", "--manifest", str(manifest),
        "--binary-mask-study", "--combined-only", "--guided-backend", "triton",
        "--lambda", "0.9", "--decode-lambda", "0.9", "--output", str(output),
        "--vqa-shards", "1", "--vqa-shard-index", "0",
        *(["--latency-tokens", "16", "--latency-baseline", "torch"] if measure_latency else []),
        *(["--skip-torch-guided"] if skip_torch else []),
    ])
    monkeypatch.setitem(sys.modules, "triton", SimpleNamespace(__version__="test"))
    monkeypatch.setattr(attention_study.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(attention_study.torch.cuda, "get_device_name", lambda: "test GPU")
    visited = []

    def collect(args, *_):
        visited.append((args.guided_backend, args.gate_replay is not None))
        data = dict(answer="A red light.", generated_tokens=3)
        budgets = args.decode_budgets
        if budgets is None:
            assert args.measure_latency == measure_latency
            if measure_latency:
                result = dict(first_token_seconds=.4, decode_seconds=1.5, generation_seconds=1.9,
                              generated_tokens=16)
                data["latency"] = dict(visual_prompt=True, results={"baseline": result, "guided": result})
            return data
        assert not args.measure_latency
        if args.gate_replay is not None:
            assert len(args.gate_replay[1]) == 1
            # The second step differs between the two guided backends.
            assert budgets.source.steps[0][-1][1] == [[False, True]]
        else:
            second = [[False, True]] if args.guided_backend == "triton" else [[True, False]]
            budgets.steps[0] = [([[1, 1]], [[True, False]], [False]), ([[1, 1]], second, [False])]
            data["generated_token_ids"] = [1, 2 if args.guided_backend == "triton" else 3, 4]
        data.update(visual_positions=[0, 2], prefill_gate={1: [2]}, decode_budgets=budgets,
                    decode_visual_links=dict(decode_visual_keys=4, decode_visual_keys_bypassed=2,
                                             decode_visual_tiles=4, decode_visual_tiles_bypassed=2))
        if args.guided_backend == "triton":
            data["tv_guided_vv"] = dict(vv_pairs=3, vv_pairs_bypassed=2,
                                         triton_prefill_qk_tiles=4, triton_prefill_qk_tiles_bypassed=1)
        return data

    monkeypatch.setattr(attention_study, "collect", collect)
    attention_study.main()
    torch_guided = [] if skip_torch else [("torch", False)]
    assert visited == [("torch", False), *torch_guided, ("triton", False), ("triton", True)]
    report = json.loads(output.read_text())
    assert report["guided_backend"] == "triton"
    guided = report["summary"]["combined_binary"]
    assert ("combined_binary_torch" in report["summary"]) != skip_torch
    if skip_torch:
        assert "torch_decode_head_steps_compared" not in guided
    else:
        assert guided["torch_decode_head_steps_compared"] == 1
        assert guided["torch_decode_mask_mismatches"] == 0
        assert guided["torch_exact_generated_token_matches"] == 0
    assert guided["triton_prefill_qk_tile_bypass_pct"] == 25
    if measure_latency:
        assert report["latency_protocol"]["baseline"] == "torch"
        assert report["latency"]["speedup_p50"] == {"ttft": 1, "tpot": 1}
        assert report["summary"]["baseline"]["mean_generated_tokens"] == 3


@pytest.mark.parametrize("history_study", [False, True])
def test_vizwiz_lf_cli_uses_all_questions_and_long_answer_scoring(tmp_path, monkeypatch, history_study):
    image = tmp_path / "image.jpg"
    image.touch()
    manifest = tmp_path / "manifest.json"
    output = tmp_path / "report.json"
    refs = ["There is a red light ahead."]
    samples = [
        dict(id=str(question_id), image=str(image), text_before="", question="What is shown?",
             benchmark=dict(name="VizWiz-LF", question_id=question_id,
                            question_text="What is shown?", reference_answers=refs))
        for question_id in range(2)
    ]
    manifest.write_text(json.dumps(dict(schema="blasst-benchmark-manifest-v1", samples=samples)))
    flag = "--decode-visual-history-study" if history_study else "--decode-visual-links"
    monkeypatch.setattr(sys, "argv", ["attention_study.py", "--benchmark", "vizwiz-lf",
                                    "--manifest", str(manifest), flag, "--output", str(output)])
    monkeypatch.setattr(attention_study.torch.cuda, "is_available", lambda: True)
    modes = []

    def collect(args, *_):
        modes.append((args.decode_visual_links, args.extend_decode_links))
        assert args.decode_tokens == 128
        assert args.question == f"What is shown?\n{VIZWIZ_LF.instruction}"
        answer = "red light" if args.decode_visual_links else refs[0]
        return dict(answer=answer, generated_tokens=12, decode_visual_links={})

    monkeypatch.setattr(attention_study, "collect", collect)
    attention_study.main()
    report = json.loads(output.read_text())
    assert report["benchmark"] == "VizWiz-LF"
    assert report["answer_metric"] == "ROUGE-L F1"
    assert len(report["cases"]) == 2
    assert report["summary"]["baseline"]["rouge_l"] == 100
    guided = report["summary"]["decode_links"]
    assert guided["rouge_l_delta_pp"] == pytest.approx(-50)
    assert guided["mean_generated_tokens"] == 12
    assert guided["mean_decode_steps"] == 11
    assert "vqa_accuracy" not in guided
    expected = [(False, False), (True, False)]
    if history_study:
        expected.append((True, True))
        assert report["summary"]["decode_links_growing"]["rouge_l"] == guided["rouge_l"]
    assert modes == expected * 2
