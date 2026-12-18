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
@pytest.mark.parametrize("exp2,kv_splits,megakernel", [
    (False, 1, False), (True, 1, False), (False, 4, False), (True, 4, False), (False, 1, True), (True, 1, True),
])
def test_combined_triton_preserves_visual_votes_and_decode_links(monkeypatch, mask_kind, dim, exp2, kv_splits,
                                                                      megakernel):
    triton = pytest.importorskip("triton")
    interpreter = triton.knobs.runtime.interpret
    if not interpreter and not torch.cuda.is_available():
        pytest.skip("requires CUDA or TRITON_INTERPRET=1")
    import triton_guided as kernels

    if megakernel:
        # Any launch of the multi-kernel decode path would fail.
        for name in ("_decode_text", "_decode_attend", "_merge_decode"):
            monkeypatch.setattr(kernels, name, None)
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
    fused = kernels.TritonGuidedAttention(visual, layers, steps, .9, .9, audit=True, exp2=exp2, kv_splits=kv_splits,
                                          megakernel=megakernel)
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
                                                exp2=exp2, kv_splits=kv_splits, megakernel=megakernel)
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


@pytest.mark.parametrize("seed", range(4))
def test_decode_megakernel_matches_multi_kernel_decode(seed):
    """Random scores and interleaved modalities reach partial links and fallback cutoffs."""
    triton = pytest.importorskip("triton")
    interpreter = triton.knobs.runtime.interpret
    if not interpreter and not torch.cuda.is_available():
        pytest.skip("requires CUDA or TRITON_INTERPRET=1")
    import triton_guided as kernels

    device, dtype = ("cpu", torch.float16) if interpreter else ("cuda", torch.bfloat16)
    rng = torch.Generator().manual_seed(seed)
    n, steps, heads, kv_heads, dim = 700 + 17 * seed, 4, 4, 2, 64
    visual = torch.zeros(n, dtype=torch.bool)
    visual[20:300] = visual[330:640] = True
    arms = [kernels.TritonGuidedAttention(visual, 1, steps, .9, .3, audit=True, megakernel=mega)
            for mega in (False, True)]
    q, k, v = (torch.randn((1, h, n + steps - 1, dim), generator=rng).to(device, dtype)
               for h in (heads, kv_heads, kv_heads))
    # Weak keys leave one visual tile unlinked. Strong leading text, which saw no
    # visual keys, sends the second KV head's queries to the fallback path.
    k[:, :, 384:512] *= 0.01
    q[..., 0] = 4
    k[:, 1, :20, 0] = 10
    for step in range(steps):
        length = n + step
        query = q[:, :, :n] if step == 0 else q[:, :, length - 1:length]
        outputs = [arm(layer=0, phase="decode" if step else "prefill", query=query, key=k[:, :, :length],
                       value=v[:, :, :length], attention_mask=None, scaling=dim ** -.5) for arm in arms]
        torch.testing.assert_close(*outputs, atol=0.005, rtol=0.02)
        assert torch.equal(arms[0].links[0][:, :length], arms[1].links[0][:, :length])
        assert torch.equal(arms[0].seen[0][:, :length], arms[1].seen[0][:, :length])
    assert torch.equal(arms[0].decode_audit, arms[1].decode_audit)
    assert torch.equal(arms[0].widths, arms[1].widths)
    counts = arms[1].audit_result()["decode_visual_links"]
    assert 0 < counts["decode_visual_keys_bypassed"] < counts["decode_visual_keys"]
    assert 0 < counts["decode_link_fallback_heads"] < counts["decode_head_steps"]


def _regrouped_reference(q, k, v, visual, dropped, log_lambda, scale):
    """Run BLASST in PyTorch on query rows grouped as active, then gated."""
    n, heads = len(visual), q.shape[1]
    rows = torch.cat(((~dropped).nonzero().flatten(), dropped.nonzero().flatten()))
    out, computed = torch.zeros(n, heads, q.shape[-1]), 0
    repeat = heads // k.shape[1]
    q, k, v = q[0].float(), k[0].float().repeat_interleave(repeat, 0), v[0].float().repeat_interleave(repeat, 0)
    for group in rows.split(128):
        keys = (~visual).nonzero().flatten() if dropped[group].all() else torch.arange(n)
        scores = q[:, group] @ k[:, keys].transpose(1, 2) * scale
        hidden = (keys > group[:, None]) | (dropped[group, None] & visual[keys])
        scores = scores.masked_fill(hidden, -torch.inf)
        running = torch.full(scores.shape[:2], -torch.inf)
        for start in range(0, len(keys), 128):
            tile = scores[..., start:start + 128]
            computed += heads * int((~hidden[:, start:start + 128]).any())
            local = tile.amax(-1)
            running = torch.maximum(running, local)
            keep = (local.isfinite() & (local - running >= log_lambda)).any(1)
            tile.masked_fill_(~keep[:, None, None], -torch.inf)
        out[group] = (scores.softmax(-1).nan_to_num() @ v[:, keys]).transpose(0, 1)
    return out, computed


@pytest.mark.parametrize("mask_kind", ["none", "bool", "additive"])
@pytest.mark.parametrize("exp2", [False, True])
@pytest.mark.parametrize("prefetch", [False, True])
@pytest.mark.parametrize("option", ["compact_prefill", "compact_megakernel"])
def test_compact_prefill_regroups_rows_without_moving_positions(monkeypatch, mask_kind, exp2, option, prefetch):
    triton = pytest.importorskip("triton")
    interpreter = triton.knobs.runtime.interpret
    if not interpreter and not torch.cuda.is_available():
        pytest.skip("requires CUDA or TRITON_INTERPRET=1")
    import triton_guided as kernels

    device, dtype = ("cpu", torch.float16) if interpreter else ("cuda", torch.bfloat16)
    rng = torch.Generator().manual_seed(3)
    if option == "compact_megakernel":
        monkeypatch.setattr(kernels, "_row_order", None)
    n, heads, dim, scale = 900, 4, 64, 64 ** -.5
    visual = torch.zeros(n, dtype=torch.bool)
    visual[20:500] = visual[530:860] = True
    positions = visual.nonzero().flatten()
    drops = {0: [], 1: positions[torch.randperm(len(positions), generator=rng)[:740]].tolist()}
    dropped = torch.zeros(n, dtype=torch.bool)
    dropped[drops[1]] = True
    q, k, v = (torch.randn((1, h, n, dim), generator=rng).to(device, dtype) for h in (heads, 2, 2))
    mask = None
    if mask_kind != "none":
        mask = torch.ones((1, 1, n, n), dtype=torch.bool, device=device).tril()
        mask[..., 150] = mask[..., 510] = False
        if mask_kind == "additive":
            mask = torch.zeros_like(mask, dtype=dtype).masked_fill(~mask, torch.finfo(dtype).min)

    def run(prefill_lambda, compact, replay=drops):
        policy = kernels.TritonGuidedAttention(visual, 2, 2, prefill_lambda, .3, audit=True, exp2=exp2,
                                               prefill_replay=replay, prefetch=prefetch and compact,
                                               **{option: compact})
        for layer in range(2):
            out = policy(layer=layer, phase="prefill", query=q, key=k, value=v, attention_mask=mask, scaling=scale)
        return policy, out[0].float().cpu()

    # With a cutoff too low to skip anything, grouping cannot change attention.
    original, expected = run(1e-30, False)
    compact, actual = run(1e-30, True)
    torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.02)
    assert torch.equal(compact.seen[1][:, :n], original.seen[1][:, :n])
    assert torch.equal(compact.links[1][:, :n], original.links[1][:, :n])

    # Votes and links depend on individual rows, including under real skipping.
    original, _ = run(.9, False, None)
    compact, _ = run(.9, True, None)
    assert torch.equal(compact.votes[2], original.votes[2])
    assert torch.equal(compact.links[1][:, :n], original.links[1][:, :n])

    compact, actual = run(.9, True)
    original, _ = run(.9, False)
    if mask is None:
        expected, computed = _regrouped_reference(q.cpu(), k.cpu(), v.cpu(), visual, dropped, math.log(.9), scale)
        torch.testing.assert_close(actual, expected, atol=0.005, rtol=0.02)
        assert int(compact.prefill_audit[1].sum()) == computed
    bypassed = [policy.prefill_audit[1].sum() for policy in (original, compact)]
    causal = 8 * 9 // 2 * heads
    assert causal - bypassed[1] > bypassed[0]


@pytest.mark.parametrize("n,drop_rate", [(90, .5), (128, 1.), (473, .93), (700, 0.), (1100, .93), (1100, 1.)])
def test_compact_megakernel_matches_two_launch_compaction(n, drop_rate):
    triton = pytest.importorskip("triton")
    interpreter = triton.knobs.runtime.interpret
    if not interpreter and not torch.cuda.is_available():
        pytest.skip("requires CUDA or TRITON_INTERPRET=1")
    import triton_guided as kernels

    device, dtype = ("cpu", torch.float16) if interpreter else ("cuda", torch.bfloat16)
    rng = torch.Generator().manual_seed(n)
    visual = torch.zeros(n, dtype=torch.bool)
    visual[15:n - 30] = True
    drops = {0: [], 1: (visual & (torch.rand(n, generator=rng) < drop_rate)).nonzero().flatten().tolist()}
    q, k, v = (torch.randn((1, h, n, 64), generator=rng).to(device, dtype) for h in (4, 2, 2))
    results = []
    for option, prefetch in (("compact_prefill", False), ("compact_megakernel", False), ("compact_megakernel", True)):
        policy = kernels.TritonGuidedAttention(visual, 2, 2, .9, .3, audit=True, prefill_replay=drops,
                                               prefetch=prefetch, **{option: True})
        for layer in range(2):
            out = policy(layer=layer, phase="prefill", query=q, key=k, value=v, attention_mask=None, scaling=.125)
        results.append((out, policy.links[1][:, :n], policy.seen[1][:, :n], policy.prefill_audit))
    for other in results[1:]:
        assert all(torch.equal(a, b) for a, b in zip(results[0], other))
