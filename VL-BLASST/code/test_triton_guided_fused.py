"""Single-launch decode must reproduce the existing two-launch policy."""
import pytest
import torch

triton = pytest.importorskip("triton")

from triton_guided import TritonGuidedAttention
from triton_guided_fused import FusedTritonGuidedAttention


@pytest.mark.parametrize("tile_vote_fraction,mask_kind,exp2,dim", [
    (0.0, "none", False, 128),
    (0.25, "none", False, 128),
    (0.25, "bool", True, 64),
    (0.25, "additive", False, 64),
    (None, "none", True, 64),
])
def test_fused_decode_matches_existing_policy(tile_vote_fraction, mask_kind, exp2, dim):
    interpreter = triton.knobs.runtime.interpret
    if not interpreter and not torch.cuda.is_available():
        pytest.skip("requires CUDA or TRITON_INTERPRET=1")
    device = "cpu" if interpreter else "cuda"
    dtype = torch.float16
    prompt, tokens, layers, heads, kv_heads = 382, 5, 2, 4, 2
    visual = torch.zeros(prompt, dtype=torch.bool)
    visual[8:350] = True
    options = dict(audit=True, exp2=exp2, tile_vote_fraction=tile_vote_fraction)
    original = TritonGuidedAttention(visual, layers, tokens, .9, .1, **options)
    fused = FusedTritonGuidedAttention(visual, layers, tokens, .9, .1, **options)
    key = torch.zeros((1, kv_heads, prompt + tokens - 1, dim), dtype=dtype, device=device)
    key[..., 0] = -4
    key[:, :, :8, 0] = 4
    key[:, 1, 128:256, 0] = 4
    key[:, 1, 350:, 0] = 4
    generator = torch.Generator().manual_seed(37)
    value = torch.randn(key.shape, generator=generator).to(device, dtype)

    for step in range(tokens):
        length = prompt + step
        rows = 1 if step else prompt
        query = torch.zeros((1, heads, rows, dim), dtype=dtype, device=device)
        query[..., 0] = 1
        mask = None
        if mask_kind != "none":
            mask = torch.ones((1, heads, rows, length), dtype=torch.bool, device=device)
            mask[:, 0, :, 2] = False
            mask[:, 1, :, 140] = False
            if step:
                mask[:, 2, :, 350:prompt] = False
            if mask_kind == "additive":
                mask = torch.zeros_like(mask, dtype=dtype).masked_fill(~mask, torch.finfo(dtype).min)
                mask[..., 351] = -.25
        for layer in range(layers):
            args = dict(layer=layer, phase="decode" if step else "prefill",
                        query=query, key=key[:, :, :length], value=value[:, :, :length],
                        attention_mask=mask, scaling=1.)
            expected = original(**args)
            actual = fused(**args)
            torch.testing.assert_close(actual, expected, atol=.005, rtol=.02)
            assert torch.equal(fused.links[layer][:, :length], original.links[layer][:, :length])
            assert torch.equal(fused.seen[layer][:, :length], original.seen[layer][:, :length])
            assert torch.equal(fused.votes[layer + 1], original.votes[layer + 1])
            if step:
                assert torch.equal(fused.decode_audit[layer, step - 1], original.decode_audit[layer, step - 1])
                assert torch.equal(fused.widths[layer, step - 1], original.widths[layer, step - 1])

    tile_counts = fused.audit_result()["attention_tiles"]
    assert tile_counts == original.audit_result()["attention_tiles"]
    assert tile_counts["decode_tiles"] == layers * heads * sum(-(-(prompt + step) // 128) for step in range(1, tokens))
    assert 0 < tile_counts["decode_tiles_skipped"] < tile_counts["decode_tiles"]
    assert fused.audit_result()["decode_visual_links"] == original.audit_result()["decode_visual_links"]
    assert not hasattr(fused, "scores")
