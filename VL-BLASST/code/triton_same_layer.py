# SPDX-License-Identifier: Apache-2.0
"""Experimental same-layer, per-head visual query gate for prefill.

Each layer runs two launches. The first computes every text query and records, per head,
which visual key tiles BLASST's cutoff kept. The second computes the visual queries and skips
a visual tile in a head when no text query tile in that same head kept it. Decode is unchanged.

Run the existing benchmark with this gate as its guided and random arms:
    python code/triton_same_layer.py --unprofiled POPE --limit 20 --output results/same-layer.json
All other arguments go to profile_guided_attention.py and run_image_benchmarks.py.
"""
import sys

import torch
import triton
import triton.language as tl

import triton_guided as base
from triton_guided import _eligible_tile_votes, _mask_arguments, _prefill_rows
from triton_guided_fused import FusedTritonGuidedAttention

GATE_NAME = "same-layer-per-head"


@triton.jit
def _prefill_selected(Q, K, V, Out, Visual, Kinds, Votes, Links, Seen, TileLinks, TileSeen, Mask,
                      selected, kind, has_text, head, q_tile,
                      N, qh, qs, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN,
                      MASK_SCALE: tl.constexpr, PROMPT_TILES: tl.constexpr, HEADS: tl.constexpr,
                      GROUP: tl.constexpr, D: tl.constexpr, CAPACITY: tl.constexpr, MASK_KIND: tl.constexpr,
                      B: tl.constexpr, REPLAY: tl.constexpr, EXP2: tl.constexpr, VISUAL: tl.constexpr):
    """Run BLASST on the selected rows of one query tile. Unselected rows get position N and are never stored."""
    row = tl.where(selected, q_tile * B + tl.arange(0, B), N)
    compact = (kind == 1) & (tl.sum(selected.to(tl.int32), 0) <= B // 2)
    if B >= 32 and compact:
        # A mixed tile with few selected rows fits a half-height tensor-core block.
        rows = tl.gather(tl.sort(row, descending=False), tl.arange(0, B // 2), 0)
        half_visual = tl.full((B // 2,), VISUAL, tl.int1)
        half_dropped = tl.full((B // 2,), False, tl.int1)
        _prefill_rows(Q, K, V, Out, Visual, Kinds, Votes, Links, Seen, TileLinks, TileSeen, Mask, Out,
                      rows, half_visual, half_dropped, True, head, q_tile, has_text,
                      N, qh, qs, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN,
                      MASK_SCALE, PROMPT_TILES, True, HEADS, GROUP, D, CAPACITY, MASK_KIND,
                      B, B // 2, False, REPLAY, EXP2)
    else:
        q_visual = tl.full((B,), VISUAL, tl.int1)
        dropped = tl.full((B,), False, tl.int1)
        _prefill_rows(Q, K, V, Out, Visual, Kinds, Votes, Links, Seen, TileLinks, TileSeen, Mask, Out,
                      row, q_visual, dropped, True, head, q_tile, has_text,
                      N, qh, qs, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN,
                      MASK_SCALE, PROMPT_TILES, True, HEADS, GROUP, D, CAPACITY, MASK_KIND,
                      B, B, False, REPLAY, EXP2)


@triton.jit
def _prefill_text(Q, K, V, Out, Visual, Kinds, Tiles, Votes, Links, Seen, TileLinks, TileSeen, Mask,
                  N, qh, qs, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN,
                  MASK_SCALE: tl.constexpr, PROMPT_TILES: tl.constexpr, HEADS: tl.constexpr,
                  GROUP: tl.constexpr, D: tl.constexpr, CAPACITY: tl.constexpr, MASK_KIND: tl.constexpr,
                  B: tl.constexpr, REPLAY: tl.constexpr, EXP2: tl.constexpr):
    head = tl.program_id(0)
    q_tile = tl.load(Tiles + tl.program_id(1))
    row = q_tile * B + tl.arange(0, B)
    selected = (row < N) & (tl.load(Visual + row, row < N, 0) == 0)
    kind = tl.load(Kinds + q_tile)
    # Each head has its own vote row, so no vote crosses heads.
    _prefill_selected(Q, K, V, Out, Visual, Kinds, Votes + head * 2 * PROMPT_TILES, Links, Seen,
                      TileLinks, TileSeen, Mask, selected, kind, kind != 2, head, q_tile,
                      N, qh, qs, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN,
                      MASK_SCALE, PROMPT_TILES, HEADS, GROUP, D, CAPACITY, MASK_KIND, B, REPLAY, EXP2, False)


@triton.jit
def _prefill_visual(Q, K, V, Out, Visual, Kinds, Tiles, Votes, Eligible, Keep, Dropped, Links, Seen,
                    ScratchLinks, ScratchSeen, Mask,
                    N, qh, qs, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN,
                    MASK_SCALE: tl.constexpr, PROMPT_TILES: tl.constexpr, HEADS: tl.constexpr,
                    GROUP: tl.constexpr, D: tl.constexpr, CAPACITY: tl.constexpr, MASK_KIND: tl.constexpr,
                    B: tl.constexpr, AUDIT: tl.constexpr, REPLAY: tl.constexpr, EXP2: tl.constexpr):
    head = tl.program_id(0)
    q_tile = tl.load(Tiles + tl.program_id(1))
    row = q_tile * B + tl.arange(0, B)
    selected = (row < N) & (tl.load(Visual + row, row < N, 0) != 0)
    if REPLAY:
        drop = tl.load(Keep + head * PROMPT_TILES + q_tile) == 0
    else:
        votes = Votes + head * 2 * PROMPT_TILES + q_tile
        if MASK_KIND == 0:
            eligible = tl.load(Eligible + q_tile)
        else:
            eligible = tl.load(votes + PROMPT_TILES)
        drop = (eligible > 0) & (tl.load(votes) == 0)
    if AUDIT:
        tl.store(Dropped + head * PROMPT_TILES + q_tile, drop)
    if drop:
        # Skip Q, K and V entirely. Visual rows carry no links.
        dims = tl.arange(0, D)
        tl.store(Out + (row[:, None] * HEADS + head) * D + dims[None, :], 0, selected[:, None])
        tl.store(Links + head * CAPACITY + row, 0, selected)
        tl.store(Seen + head * CAPACITY + row, False, selected)
    else:
        # The text pass owns the tile history of mixed tiles, so this pass writes its own to scratch.
        kind = tl.load(Kinds + q_tile)
        _prefill_selected(Q, K, V, Out, Visual, Kinds, Votes, Links, Seen, ScratchLinks, ScratchSeen, Mask,
                          selected, kind, kind < 0, head, q_tile,
                          N, qh, qs, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN,
                          MASK_SCALE, PROMPT_TILES, HEADS, GROUP, D, CAPACITY, MASK_KIND, B, True, EXP2, True)


_CONFIGS = [triton.Config({}, num_warps=warps, num_stages=stages) for warps in (4, 8) for stages in (1, 2, 3)]
_prefill_text_tuned = triton.autotune(
    _CONFIGS, key=["CAPACITY", "D", "GROUP", "MASK_KIND", "REPLAY", "EXP2"], reset_to_zero=["Votes"],
)(_prefill_text)
_prefill_visual_tuned = triton.autotune(
    _CONFIGS, key=["CAPACITY", "D", "GROUP", "MASK_KIND", "AUDIT", "REPLAY", "EXP2"],
)(_prefill_visual)


class SameLayerTritonGuidedAttention(FusedTritonGuidedAttention):
    """Gate visual query tiles with the same layer's and same head's text votes.

    prefill_gate and prefill_replay map layer * heads + head to dropped positions, so the
    benchmark's random control samples a separate matched tile set for each layer and head.
    Prefill counters sum over heads. Percentages stay comparable with the pooled gates.
    """

    def __init__(self, visual, layers, *args, prefill_replay=None, tile_vote_fraction=0., **kwargs):
        if tile_vote_fraction != 0:
            raise ValueError("The same-layer gate drops tiles with zero votes and takes no vote fraction")
        super().__init__(visual, layers, *args, tile_vote_fraction=0., **kwargs)
        self.head_replay = prefill_replay
        self.visual_counts = [int(chunk.sum()) for chunk in self.visual.split(base.TILE)]
        self.tile_sizes = [len(chunk) for chunk in self.visual.split(base.TILE)]

    def _initialize(self, query):
        super()._initialize(query)
        device, heads = query.device, query.shape[1]
        self.heads = heads
        self.eligible = _eligible_tile_votes(self.visual, 1).to(device)
        self.votes = torch.zeros((len(self.lengths), heads, 2 * self.prompt_tiles),
                                 device=device, dtype=torch.int32).unbind(0)
        geometry = list(enumerate(zip(self.visual_counts, self.tile_sizes)))
        self.text_tiles = torch.tensor([tile for tile, (count, size) in geometry if count < size],
                                       device=device, dtype=torch.int32)
        self.visual_query_tiles = torch.tensor([tile for tile, (count, _) in geometry if count],
                                               device=device, dtype=torch.int32)
        self.scratch_links = torch.empty_like(self.tile_links[0])
        self.scratch_seen = torch.empty_like(self.tile_seen[0])
        shape = len(self.lengths), heads, self.prompt_tiles
        if self.audit:
            self.dropped = torch.zeros(shape, device=device, dtype=torch.bool)
        if self.head_replay is not None:
            keep = torch.ones(shape, dtype=torch.int32)
            for key, rows in self.head_replay.items():
                if not 0 <= key < len(self.lengths) * heads:
                    raise ValueError("Same-layer replay keys must be layer * heads + head")
                tiles = sorted({position // base.TILE for position in rows})
                if len(rows) != sum(self.visual_counts[tile] for tile in tiles) or not self.visual[list(rows)].all():
                    raise ValueError("Same-layer replay must drop all visual rows of each selected tile")
                keep[key // heads, key % heads, tiles] = 0
            self.keep = keep.to(device).unbind(0)

    def tile_votes(self, layer):
        """Votes and eligible observations per head and key tile."""
        votes, eligible = self.votes[layer].chunk(2, dim=1)
        return votes, eligible if self.prefill_mask_kind else self.eligible.expand_as(votes)

    def __call__(self, *, layer, phase, query, key, value, attention_mask, scaling):
        if phase != "prefill":
            return super().__call__(layer=layer, phase=phase, query=query, key=key, value=value,
                                    attention_mask=attention_mask, scaling=scaling)
        if not ((query.is_cuda or triton.knobs.runtime.interpret)
                and query.shape[0] == 1 and query.dtype in (torch.float16, torch.bfloat16)
                and key.dtype == value.dtype == query.dtype and query.shape[-1] in (64, 128)
                and query.stride(-1) == key.stride(-1) == value.stride(-1) == 1):
            raise ValueError("Same-layer guidance requires batch-one CUDA FP16/BF16 QKV with head size 64 or 128")
        heads, rows, dim = query.shape[1:]
        n = key.shape[-2]
        if not (0 <= layer < len(self.lengths) and rows == n == self.prompt and self.lengths[layer] == 0
                and (layer == 0 or self.lengths[layer - 1] == n)):
            raise ValueError("Same-layer guidance requires one full, sequential prefill")
        (mask, mh, mq, mk), mask_min, mask_kind = _mask_arguments(attention_mask, query, n)
        if layer == 0:
            self._initialize(query)
            self.prefill_mask_kind = mask_kind
        elif mask_kind != self.prefill_mask_kind:
            raise ValueError("Same-layer guidance requires the same mask type in every prefill layer")
        out = torch.empty((1, rows, heads, dim), device=query.device, dtype=query.dtype)
        replay = self.head_replay is not None
        schedule = {} if self.autotune else {"num_warps": 8}
        geometry = (n, *query.stride()[1:3], *key.stride()[1:3], *value.stride()[1:3], mh, mq, mk,
                    scaling * self.score_scale, self.lambdas[0], mask_min, self.score_scale, self.prompt_tiles,
                    heads, heads // key.shape[1], dim, self.capacity, mask_kind, base.TILE)
        # Both launches share one CUDA stream, so the visual pass sees this layer's finished votes.
        if len(self.text_tiles):
            text_kernel = _prefill_text_tuned if self.autotune else _prefill_text
            text_kernel[(heads, len(self.text_tiles))](
                query, key, value, out, self.visual_gpu, self.kinds, self.text_tiles, self.votes[layer],
                self.links[layer], self.seen[layer], self.tile_links[layer], self.tile_seen[layer], mask,
                *geometry, replay, self.exp2, **schedule,
            )
        if len(self.visual_query_tiles):
            visual_kernel = _prefill_visual_tuned if self.autotune else _prefill_visual
            visual_kernel[(heads, len(self.visual_query_tiles))](
                query, key, value, out, self.visual_gpu, self.kinds, self.visual_query_tiles, self.votes[layer],
                self.eligible, self.keep[layer] if replay else self.eligible,
                self.dropped[layer] if self.audit else out,
                self.links[layer], self.seen[layer], self.scratch_links, self.scratch_seen, mask,
                *geometry, self.audit, replay, self.exp2, **schedule,
            )
        self.lengths[layer] = n
        return out

    def audit_result(self):
        # The base class checks and counts decode. Its pooled prefill counters are replaced below.
        self.prefill_replay = {0: []}
        trace = super().audit_result()
        self.prefill_replay = None
        # This gate's prefill launches do not count attended tiles.
        for key in ("prefill_tiles", "prefill_tiles_skipped"):
            del trace["attention_tiles"][key]

        dropped = self.dropped.cpu()
        visual_counts, sizes = torch.tensor(self.visual_counts), torch.tensor(self.tile_sizes)
        if self.head_replay is not None:
            expected = torch.stack(self.keep).cpu() == 0
        else:
            votes, eligible = (torch.stack(items).cpu()
                               for items in zip(*(self.tile_votes(layer) for layer in range(len(self.lengths)))))
            expected = (eligible > 0) & (votes == 0)
        if not torch.equal(dropped, expected & (visual_counts > 0)):
            raise RuntimeError("Same-layer prefill did not apply the requested visual tile mask")

        def per_tile(values):
            return torch.stack([chunk.sum() for chunk in values.split(base.TILE)])

        copies = len(self.lengths) * self.heads
        drops = dropped.sum((0, 1))  # Layer-head pairs that dropped each tile.
        tile = torch.arange(self.prompt_tiles)
        products = tile + 1  # Causal key tiles seen by each query tile.
        pure, mixed = visual_counts == sizes, (visual_counts > 0) & (visual_counts < sizes)
        vv = per_tile(self.visual.cumsum(0) * self.visual)
        vt = per_tile((~self.visual).cumsum(0) * self.visual)
        half = base.TILE // 2 if base.TILE >= 32 else 0
        text_half = mixed & (sizes - visual_counts <= half)
        visual_half = mixed & (visual_counts <= half)
        rows = int(visual_counts.sum()) * copies
        trace["tv_guided_vv"] = dict(
            visual_query_tokens=rows,
            visual_query_tokens_gateable=rows,
            visual_query_tokens_selected=rows - int((drops * visual_counts).sum()),
            vv_pairs=int(vv.sum()) * copies,
            vv_pairs_bypassed=int((drops * vv).sum()),
            vt_pairs=int(vt.sum()) * copies,
            vt_pairs_bypassed=int((drops * vt).sum()),
            triton_prefill_qk_tiles=int(products.sum()) * copies,
            triton_prefill_qk_tiles_bypassed=int((drops * products * pure).sum()),
            # Mixed tiles run once per pass, so an active visual part costs products a joint kernel would not need.
            triton_prefill_extra_mixed_qk_tiles=int(((copies - drops) * products * mixed).sum()),
            triton_prefill_half_height_qk_tiles=int(
                (copies * products * text_half + (copies - drops) * products * visual_half).sum()),
            triton_prefill_visual_query_tiles=int(pure.sum()) * copies,
            triton_prefill_visual_query_tiles_skipped=int((drops * pure).sum()),
        )
        positions = [(chunk.nonzero().flatten() + index * base.TILE).tolist()
                     for index, chunk in enumerate(self.visual.split(base.TILE))]
        trace["prefill_gate"] = {
            layer * self.heads + head: [position for index in dropped[layer, head].nonzero().flatten().tolist()
                                        for position in positions[index]]
            for layer in range(len(self.lengths)) for head in range(self.heads)
        }
        return trace


def build_attention(*args, **options):
    """The runner's row-gate arm passes no tile gate. Keep that arm on the existing implementation."""
    if options.get("tile_vote_fraction") is None:
        return FusedTritonGuidedAttention(*args, **options)
    return SameLayerTritonGuidedAttention(*args, **options)


def main():
    import profile_guided_attention as profile
    import run_image_benchmarks as suite

    arguments = sys.argv[1:]
    if not any(item == "--output" or item.startswith("--output=") for item in arguments):
        raise SystemExit("--output is required, so this experiment cannot overwrite the existing gate's results")
    if any(item == "--variant" or item.startswith("--variant=") for item in arguments):
        raise SystemExit("--variant is fixed: this script pairs the same-layer prefill gate with fused decode")
    original_argv, original_class, original_write = sys.argv, profile.FusedTritonGuidedAttention, suite.write_json

    def write_labeled(path, report):
        if "settings" in report:
            report["settings"]["prefill_gate"] = GATE_NAME
        original_write(path, report)

    print(f"Guided arm: {GATE_NAME} prefill gate with the fused decoder (shown below as 'fused')", flush=True)
    sys.argv = [original_argv[0], "--variant", "fused", "--comparison", "combined",
                "--guided-backend", "triton", "--prefill-tile-gate", *arguments]
    profile.FusedTritonGuidedAttention, suite.write_json = build_attention, write_labeled
    try:
        profile.main()
    finally:
        sys.argv = original_argv
        profile.FusedTritonGuidedAttention, suite.write_json = original_class, original_write


if __name__ == "__main__":
    main()
