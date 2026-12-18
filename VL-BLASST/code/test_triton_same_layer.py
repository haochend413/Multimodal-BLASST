"""Check the same-layer, per-head prefill gate against a direct PyTorch calculation."""
from argparse import Namespace
import math

import pytest
import torch

triton = pytest.importorskip("triton")

import triton_guided
import triton_guided_fused
import triton_same_layer
from run_image_benchmarks import TritonRun
from triton_same_layer import SameLayerTritonGuidedAttention, build_attention

TILE, PROMPT, LAYERS, HEADS, KV_HEADS, DIM, LAM = 32, 300, 2, 4, 2, 64, .9


@pytest.fixture
def setup(monkeypatch):
    interpreter = triton.knobs.runtime.interpret
    if not interpreter and not torch.cuda.is_available():
        pytest.skip("requires CUDA or TRITON_INTERPRET=1")
    for module in (triton_guided, triton_guided_fused):
        monkeypatch.setattr(module, "TILE", TILE)
    device = "cpu" if interpreter else "cuda"
    # Text, a long image, a short label, a second image, then a partial last tile.
    visual = torch.zeros(PROMPT, dtype=torch.bool)
    visual[20:150] = True
    visual[158:285] = True
    generator = torch.Generator().manual_seed(3)

    def layer_qkv():
        def make(heads, length):
            return torch.randn((1, length, heads, DIM), generator=generator)
        q, k, v = make(HEADS, PROMPT + 3), make(KV_HEADS, PROMPT + 3), make(KV_HEADS, PROMPT + 3)
        k[:, 64:96] = 0  # No head keeps this image tile.
        k[:, 192:224, 0] = 0  # Only heads 2 and 3 can keep this one.
        k[:, 32:64, 1] = 0  # Only heads 0 and 1 can keep this one.
        return [item.to(device, torch.float16).transpose(1, 2) for item in (q, k, v)]

    return device, visual, [layer_qkv() for _ in range(LAYERS)]


def causal_mask(kind, device):
    allowed = torch.ones(PROMPT, PROMPT, dtype=torch.bool).tril()
    if kind == "none":
        return allowed, None
    allowed[:, 224:256] = False  # Hidden from everyone, so it has no possible votes and must stay active.
    mask = allowed[None, None].to(device)
    if kind == "additive":
        mask = torch.zeros(mask.shape, device=device, dtype=torch.float16).masked_fill(
            ~mask, torch.finfo(torch.float16).min)
    return allowed, mask


def reference(q, k, v, visual, allowed, forced=None):
    """Text queries first, then the visual queries of tiles their own head kept."""
    k, v = (item.repeat_interleave(HEADS // KV_HEADS, dim=1) for item in (k, v))
    q, k, v = (item[0, :, :PROMPT].float().cpu() for item in (q, k, v))
    scores = (q @ k.transpose(-1, -2) / DIM ** .5).masked_fill(~allowed, -math.inf)
    tile = torch.arange(PROMPT) // TILE
    tiles = int(tile[-1]) + 1
    out = torch.zeros(HEADS, PROMPT, DIM)
    dropped = torch.zeros(HEADS, tiles, dtype=torch.bool)
    for head in range(HEADS):
        votes, eligible = torch.zeros(tiles), torch.zeros(tiles)
        for wants_visual in (False, True):
            if wants_visual:
                dropped[head] = (eligible > 0) & (votes == 0) if forced is None else forced[head]
            for q_tile in range(tiles):
                rows = (tile == q_tile) & (visual == wants_visual)
                if not rows.any() or (wants_visual and dropped[head, q_tile]):
                    continue
                maximum = torch.full((int(rows.sum()),), -math.inf)
                numerator, total = torch.zeros(len(maximum), DIM, dtype=torch.double), torch.zeros(len(maximum))
                for k_tile in range(q_tile + 1):
                    keys = tile == k_tile
                    block = scores[head][rows][:, keys]
                    local = block.amax(1)
                    maximum = torch.maximum(maximum, local)
                    if not wants_visual:
                        seen = block[:, visual[keys]]
                        eligible[k_tile] += (seen > -math.inf).any()
                        votes[k_tile] += ((seen > -math.inf) & (seen - maximum[:, None] >= math.log(LAM))).any()
                    if ((local > -math.inf) & (local - maximum >= math.log(LAM))).any():
                        weights = block.double().exp()
                        numerator += weights @ v[head, keys].double()
                        total += weights.sum(1)
                out[head, rows] = (numerator / torch.where(total > 0, total, 1.)[:, None]).float()
    return out, dropped


def prefill(hook, layers, mask):
    return [hook(layer=layer, phase="prefill", query=q[:, :, :PROMPT], key=k[:, :, :PROMPT],
                 value=v[:, :, :PROMPT], attention_mask=mask, scaling=DIM ** -.5)
            for layer, (q, k, v) in enumerate(layers)]


@pytest.mark.parametrize("autotune", [False, True])
@pytest.mark.parametrize("mask_kind,exp2", [("none", False), ("none", True), ("bool", False), ("additive", True)])
def test_visual_tiles_follow_their_own_heads_text_votes(setup, mask_kind, exp2, autotune):
    device, visual, layers = setup
    if autotune and device == "cpu":
        pytest.skip("autotuning requires CUDA")
    allowed, mask = causal_mask(mask_kind, device)
    options = dict(audit=True, exp2=exp2, autotune=autotune, tile_vote_fraction=0.)
    hook = SameLayerTritonGuidedAttention(visual, LAYERS, 4, LAM, LAM, **options)
    existing = triton_guided_fused.FusedTritonGuidedAttention(visual, LAYERS, 4, LAM, LAM, **options)
    outputs = prefill(hook, layers, mask)
    prefill(existing, layers, mask)
    masks = []
    for layer, (q, k, v) in enumerate(layers):
        expected, dropped = reference(q, k, v, visual, allowed)
        torch.testing.assert_close(outputs[layer][0].transpose(0, 1).float().cpu(), expected, atol=.02, rtol=.02)
        assert torch.equal(hook.dropped[layer].cpu(), dropped)
        masks.append(dropped)
        # Text attends exactly as before, so decode receives the same links.
        text = ~visual
        assert torch.equal(hook.links[layer][:, :PROMPT][:, text], existing.links[layer][:, :PROMPT][:, text])
        assert torch.equal(hook.seen[layer][:, :PROMPT][:, text], existing.seen[layer][:, :PROMPT][:, text])
        for tile in hook.text_tiles.tolist():
            assert torch.equal(hook.tile_links[layer][:, tile], existing.tile_links[layer][:, tile])
            assert torch.equal(hook.tile_seen[layer][:, tile], existing.tile_seen[layer][:, tile])
    masks = torch.stack(masks)
    assert masks[:, :, 2].all()  # Layer 0 is gated too.
    assert masks[:, :2, 6].all() and masks[:, 2:, 1].all()
    assert not masks[:, 2:, 6].all() and not masks[:, :2, 1].all()  # Heads really disagree.
    if mask_kind != "none":
        assert not masks[:, :, 7].any()

    for step in range(1, 4):
        for layer, (q, k, v) in enumerate(layers):
            length = PROMPT + step
            arguments = dict(layer=layer, phase="decode", query=q[:, :, length - 1:length], key=k[:, :, :length],
                             value=v[:, :, :length], attention_mask=None, scaling=DIM ** -.5)
            torch.testing.assert_close(hook(**arguments), existing(**arguments), atol=0, rtol=0)

    trace, old = hook.audit_result(), existing.audit_result()
    assert trace["decode_budgets"].steps == old["decode_budgets"].steps
    assert trace["decode_visual_links"] == old["decode_visual_links"]
    counts = trace["tv_guided_vv"]
    tile = torch.arange(PROMPT) // TILE
    dropped_rows = masks[:, :, tile] & visual
    assert counts["visual_query_tokens"] - counts["visual_query_tokens_selected"] == int(dropped_rows.sum())
    causal = torch.ones(PROMPT, PROMPT, dtype=torch.bool).tril()
    assert counts["vv_pairs_bypassed"] == int((dropped_rows[..., None] & causal & visual).sum())
    assert counts["vt_pairs_bypassed"] == int((dropped_rows[..., None] & causal & ~visual).sum())
    pure = torch.tensor([bool(visual[tile == index].all()) for index in range(10)])
    assert counts["triton_prefill_visual_query_tiles"] == int(pure.sum()) * LAYERS * HEADS
    assert counts["triton_prefill_visual_query_tiles_skipped"] == int((masks & pure).sum())
    assert counts["triton_prefill_qk_tiles_bypassed"] == int(((masks & pure) * torch.arange(1, 11)).sum())


def test_random_control_matches_each_head_in_the_benchmark_runner(setup, monkeypatch):
    device, visual, layers = setup
    monkeypatch.setattr(triton_guided, "TritonGuidedAttention", build_attention)
    monkeypatch.setitem(triton_same_layer.base.__dict__, "TILE", TILE)
    import blasst_attn as ba
    monkeypatch.setitem(ba.STATE, "qkv_hook", None)
    args = Namespace(comparison="combined", guided_backend="triton", tile_size=TILE, seed=7,
                     prefill_lambda=LAM, decode_lambda=LAM, prefill_tile_vote_fraction=0.)
    masks, counts, traces = {}, {}, {}
    for arm in ("guided", "random"):
        run = TritonRun(args, arm, masks, 2)
        run.num_layers, run.prompt_key = LAYERS, "prompt"
        run.counts["visual_prompts"] = 1
        run.start_visual_prompt(visual, 1, "seed")
        policy = run.policy
        assert isinstance(policy, SameLayerTritonGuidedAttention)
        outputs = prefill(policy, layers, None)
        for layer, (q, k, v) in enumerate(layers):
            expected, _ = reference(q, k, v, visual, torch.ones(PROMPT, PROMPT, dtype=torch.bool).tril(),
                                    policy.dropped[layer].cpu())
            torch.testing.assert_close(outputs[layer][0].transpose(0, 1).float().cpu(), expected, atol=.02, rtol=.02)
            policy(layer=layer, phase="decode", query=q[:, :, PROMPT:PROMPT + 1], key=k[:, :, :PROMPT + 1],
                   value=v[:, :, :PROMPT + 1], attention_mask=None, scaling=DIM ** -.5)
        traces[arm] = policy.dropped.cpu()
        run.finish_prompt()
        counts[arm] = run.counts
    assert counts["guided"]["dropped_rows"] == counts["random"]["dropped_rows"] > 0
    assert counts["guided"]["decode_visual_keys_bypassed"] == counts["random"]["decode_visual_keys_bypassed"]
    for name in ("triton_prefill_visual_query_tiles_skipped", "triton_prefill_visual_query_tiles"):
        assert counts["guided"][name] == counts["random"][name]
    assert torch.equal(traces["guided"].sum(-1), traces["random"].sum(-1))
    assert not torch.equal(traces["guided"], traces["random"])


def test_row_gate_arm_keeps_the_existing_implementation():
    visual = torch.ones(8, dtype=torch.bool)
    assert type(build_attention(visual, 1, 2, .9, .9)) is triton_guided_fused.FusedTritonGuidedAttention
    with pytest.raises(ValueError, match="zero votes"):
        build_attention(visual, 1, 2, .9, .9, tile_vote_fraction=.25)
