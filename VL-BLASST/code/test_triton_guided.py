"""Check fused gates against PyTorch, on CUDA or under the Triton interpreter."""
import math
from random import Random
from types import SimpleNamespace

import pytest
import torch

import blasst_attn as ba
from binary_phase_controls import DecodeBudgets, compare_guided_backends
from decode_visual_links import DecodeVisualLinks
from tv_guided_vv import TVGuidedVV


@pytest.mark.parametrize("mask_kind", ["none", "bool", "additive"])
@pytest.mark.parametrize("dim", [64, 128])
@pytest.mark.parametrize("exp2,kv_splits", [(False, 1), (True, 1), (False, 4), (True, 4)])
def test_combined_triton_preserves_visual_votes_and_decode_links(monkeypatch, mask_kind, dim, exp2, kv_splits):
    triton = pytest.importorskip("triton")
    interpreter = triton.knobs.runtime.interpret
    if not interpreter and not torch.cuda.is_available():
        pytest.skip("requires CUDA or TRITON_INTERPRET=1")
    import triton_guided as kernels

    device = "cpu" if interpreter else "cuda"
    dtype = torch.float16 if interpreter else torch.bfloat16
    n, layers, steps, heads, kv_heads = 424, 2, 3, 4, 2
    # The second decode step crosses the split-KV threshold.
    monkeypatch.setattr(kernels, "GUIDED_KV_SPLIT_MIN_TOKENS", n + 2)
    visual = torch.zeros(n, dtype=torch.bool)
    visual[16:400] = True
    ref_gate = TVGuidedVV(visual, 128, None, token_gate="vv")
    ref_budgets = DecodeBudgets()
    ref_links = DecodeVisualLinks(visual, 128, extend_history=True, budgets=ref_budgets)
    fused = kernels.TritonGuidedAttention(visual, layers, steps, .9, .9, audit=True, exp2=exp2, kv_splits=kv_splits)
    for name, value in dict(tv_guided_vv=ref_gate, decode_visual_links=ref_links, qkv_hook=None,
                            collect_stats=False, ln_lam=math.log(.9), decode_override=True,
                            decode_lam=.9, decode_enabled=True).items():
        monkeypatch.setitem(ba.STATE, name, value)

    # First KV head uses fallback in decode. The second sees and retains one
    # pure visual tile, while the other pure visual tile gets no prefill votes.
    key = torch.zeros((1, n + steps - 1, kv_heads, dim), dtype=dtype, device=device).transpose(1, 2)
    key[..., 0] = -6
    key[:, :, :16, 0] = 6
    key[:, 1, 128:256, 0] = 6
    key[:, 1, 400:n, 0] = 6
    generator = torch.Generator().manual_seed(42)
    value = torch.randn((1, n + steps - 1, kv_heads, dim), generator=generator).to(device, dtype).transpose(1, 2)
    inputs = []
    for step in range(steps):
        rows, length = (1 if step else n), n + step
        query = torch.zeros((1, rows, heads, dim), device=device, dtype=dtype).transpose(1, 2)
        query[..., 0] = 1
        mask = None
        if mask_kind != "none":
            mask = torch.ones((1, 1, rows, length), device=device, dtype=torch.bool)
            mask[..., 15] = False
            mask[..., 150] = False
            if mask_kind == "additive":
                mask = torch.zeros_like(mask, dtype=dtype).masked_fill(~mask, torch.finfo(dtype).min)
                mask[..., 401] = -0.25
        for layer in range(layers):
            k, v = key[:, :, :length], value[:, :, :length]
            ref, _ = ba.blasst_attention_forward(SimpleNamespace(layer_idx=layer), query, k, v, mask, scaling=1.0)
            out = fused(layer=layer, phase="decode" if step else "prefill", query=query,
                        key=k, value=v, attention_mask=mask, scaling=1.0)
            torch.testing.assert_close(out, ref, atol=0.005, rtol=0.02)
            ref_history, ref_seen, _, visual_tiles, _ = ref_links.layers[layer]
            packed = fused.links[layer][:, :length]
            unpacked = ((packed[..., None] >> visual_tiles) & 1).bool()
            assert torch.equal(unpacked, ref_history)
            assert torch.equal(fused.seen[layer][:, :length], ref_seen)
            if not step:
                assert torch.equal(fused.votes[layer + 1].cpu().bool()[visual],
                                   ref_gate.previous["token_had_vote"][visual])
        inputs.append((query, k, v, mask))
    assert ref_gate.layers[1]["vv_pairs_bypassed"] > 0
    assert 0 < ref_links.counts["decode_link_fallback_heads"] < ref_links.counts["decode_head_steps"]
    assert ref_links.counts["decode_visual_keys_bypassed"] > 0
    trace = fused.audit_result()
    reference = dict(prefill_gate={row["layer"]: row["dropped_token_positions"] for row in ref_gate.layers},
                     visual_positions=visual.nonzero().flatten().tolist(), decode_budgets=ref_budgets,
                     generated_token_ids=[1, 2, 3])
    agreement = compare_guided_backends(reference, dict(trace, generated_token_ids=[1, 2, 3]))
    assert agreement["torch_prefill_row_mask_mismatches"] == 0
    assert agreement["torch_decode_mask_mismatches"] == 0
    assert agreement["torch_decode_fallback_mismatches"] == 0
    assert agreement["torch_decode_head_steps_compared"] == layers * (steps - 1) * heads
    assert trace["tv_guided_vv"]["triton_prefill_qk_tiles_bypassed"] > 0
    assert trace["decode_visual_links"]["decode_visual_keys_bypassed"] == ref_links.counts["decode_visual_keys_bypassed"]

    # Use different rows at layer one and replay key budgets from the fused arm.
    drops = {0: [], 1: Random(7).sample(trace["visual_positions"], len(trace["prefill_gate"][1]))}
    replay = DecodeBudgets(Random(7), trace["decode_budgets"], sample_keys=True)
    ref_random = DecodeBudgets(Random(7), trace["decode_budgets"], sample_keys=True)
    fused_random = kernels.TritonGuidedAttention(visual, layers, steps, .9, .9, audit=True,
                                                prefill_replay=drops, decode_replay=replay,
                                                exp2=exp2, kv_splits=kv_splits)
    monkeypatch.setitem(ba.STATE, "tv_guided_vv", TVGuidedVV(visual, 128, None, token_gate="vv", replay=drops))
    monkeypatch.setitem(ba.STATE, "decode_visual_links",
                        DecodeVisualLinks(visual, 128, extend_history=True, budgets=ref_random))
    for step, (q, k, v, mask) in enumerate(inputs):
        for layer in range(layers):
            ref, _ = ba.blasst_attention_forward(SimpleNamespace(layer_idx=layer), q, k, v, mask, scaling=1.0)
            out = fused_random(layer=layer, phase="decode" if step else "prefill", query=q,
                               key=k, value=v, attention_mask=mask, scaling=1.0)
            torch.testing.assert_close(out, ref, atol=0.005, rtol=0.02)
    randomized = fused_random.audit_result()
    assert randomized["decode_visual_links"]["decode_visual_keys_bypassed"] == (
        trace["decode_visual_links"]["decode_visual_keys_bypassed"]
    )
    assert replay.keys_reassigned == ref_random.keys_reassigned > 0


@pytest.mark.parametrize("kv_splits", [1, 4])
def test_whole_tile_gate_matches_query_replay_and_decode_history(monkeypatch, kv_splits):
    triton = pytest.importorskip("triton")
    interpreter = triton.knobs.runtime.interpret
    if not interpreter and not torch.cuda.is_available():
        pytest.skip("requires CUDA or TRITON_INTERPRET=1")
    import triton_guided as kernels

    tile, n, layers, tokens, heads, dim = 32, 127, 3, 4, 2, 64
    monkeypatch.setattr(kernels, "TILE", tile)
    monkeypatch.setattr(kernels, "GUIDED_KV_SPLIT_MIN_TOKENS", n + 1)
    monkeypatch.setattr(ba, "TILE", tile)
    device = "cpu" if interpreter else "cuda"
    dtype = torch.float16
    visual = torch.zeros(n, dtype=torch.bool)
    visual[8:72] = True
    drops = {0: [], 1: list(range(8, 72)), 2: [*range(8, 32), *range(64, 72)]}
    ref_gate = TVGuidedVV(visual, tile, None, token_gate="whole", replay=drops)
    ref_budgets = DecodeBudgets()
    ref_links = DecodeVisualLinks(visual, tile, extend_history=True, budgets=ref_budgets)
    for name, item in dict(tv_guided_vv=ref_gate, decode_visual_links=ref_links, qkv_hook=None,
                           collect_stats=False, ln_lam=math.log(.9), decode_override=True,
                           decode_lam=.9, decode_enabled=True).items():
        monkeypatch.setitem(ba.STATE, name, item)
    fused = kernels.TritonGuidedAttention(
        visual, layers, tokens, .9, .9, audit=True, kv_splits=kv_splits, tile_vote_fraction=.75,
    )

    keys = [torch.zeros((1, heads, n + tokens - 1, dim), device=device, dtype=dtype) for _ in range(layers)]
    for layer, key in enumerate(keys):
        key[..., 0] = 4
        key[:, :, 8:72, 0] = -4
        key[:, 0, 32:64, 0] = 4
        if layer == 1:
            key[:, 1, 32:64, 0] = 4
    generator = torch.Generator().manual_seed(24)
    value = torch.randn(keys[0].shape, generator=generator).to(device, dtype)
    for step in range(tokens):
        length = n + step
        query = torch.zeros((1, heads, 1 if step else n, dim), device=device, dtype=dtype)
        query[..., 0] = 1
        mask = None
        if step == 2:
            mask = torch.ones((1, heads, 1, length), device=device, dtype=torch.bool)
            mask[:, 0, :, 72:127] = False
            mask[:, 0, :, 77] = True
        for layer, key in enumerate(keys):
            k, v = key[..., :length, :], value[..., :length, :]
            ref, _ = ba.blasst_attention_forward(SimpleNamespace(layer_idx=layer), query, k, v, mask, scaling=1.)
            out = fused(layer=layer, phase="decode" if step else "prefill", query=query,
                        key=k, value=v, attention_mask=mask, scaling=1.)
            torch.testing.assert_close(out, ref, atol=.005, rtol=.02)
            if not step and drops[layer]:
                assert torch.count_nonzero(out[:, drops[layer]]) == 0
            for block in range(length // tile):
                first, end = block * tile, (block + 1) * tile
                history = fused.links[layer][:, first:end]
                bits = torch.arange((n + tile - 1) // tile, device=device)
                unpacked = (history[..., None] >> bits & 1).bool()
                aggregate = (fused.tile_links[layer][:, block, None] >> bits & 1).bool()
                assert torch.equal(aggregate, unpacked.any(dim=1))
                assert torch.equal(fused.tile_seen[layer][:, block], fused.seen[layer][:, first:end].any(dim=1))
    trace = fused.audit_result()
    assert trace["prefill_gate"] == drops
    assert trace["tv_guided_vv"]["triton_prefill_visual_query_tiles"] == 3
    assert trace["tv_guided_vv"]["triton_prefill_visual_query_tiles_skipped"] == 1
    assert trace["tv_guided_vv"]["triton_prefill_qk_tiles_bypassed"] == 2 * heads
    assert trace["tv_guided_vv"]["triton_prefill_half_height_qk_tiles"] == 2 * heads
    assert trace["tv_guided_vv"]["vt_pairs_bypassed"] > 0
    assert trace["decode_budgets"].steps == ref_budgets.steps
