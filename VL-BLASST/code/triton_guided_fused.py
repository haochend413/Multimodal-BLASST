# SPDX-License-Identifier: Apache-2.0
"""Experimental single-launch decoder using the existing guided prefill.

The text-key scores live in an on-chip Triton tensor throughout decode.
Each program owns one query head and all its cached key tiles.
"""
import torch
import triton
import triton.language as tl

from triton_guided import (
    TILE,
    TritonGuidedAttention,
    _exp,
    _mask_arguments,
    _max,
    _or,
    _store_decode_history,
)


@triton.jit
def _decode_fused(Q, K, V, Out, Visual, Kinds, Links, Seen, Mask,
                  RandomKeys, RandomFallback, Audit, Widths, TileLinks, TileSeen,
                  N, PROMPT, qh, kh, ks, vh, vs, mh, mk, SCALE, LOG_LAMBDA,
                  MASK_MIN, MASK_SCALE: tl.constexpr, GROUP: tl.constexpr,
                  D: tl.constexpr, CAPACITY: tl.constexpr, MASK_KIND: tl.constexpr,
                  B: tl.constexpr, SCAN: tl.constexpr, AUDIT: tl.constexpr,
                  REPLAY: tl.constexpr, PROMPT_TILES: tl.constexpr,
                  EXP2: tl.constexpr, TILE_GATE: tl.constexpr):
    head = tl.program_id(0)
    kv_head = head // GROUP
    positions = tl.arange(0, SCAN)
    tiles = tl.arange(0, SCAN // B)
    lane = tl.arange(0, B)
    dims = tl.arange(0, D)
    q = tl.load(Q + head * qh + dims).to(tl.float32)

    # Compute only text-key scores, keeping the original tile geometry.
    # A pure visual tile supplies no text scores and never loads text K.
    text_matrix = tl.full((SCAN // B, B), float("-inf"), tl.float32)
    for tile in range(tl.cdiv(N, B)):
        col = tile * B + lane
        pure_vision = tl.load(Kinds + tile, tile * B < PROMPT, 0) == 2
        if not pure_vision or (tile + 1) * B > PROMPT:
            visual = tl.load(Visual + col, col < PROMPT, 0)
            allowed = (col < N) & ~visual
            if MASK_KIND != 0:
                mask = tl.load(Mask + head * mh + col * mk, col < N, 0)
                if MASK_KIND == 1:
                    allowed &= mask
                else:
                    allowed &= mask > MASK_MIN
            k = tl.load(K + kv_head * kh + col[:, None] * ks + dims[None, :],
                        allowed[:, None], 0).to(tl.float32)
            score = tl.sum(k * q[None, :], 1) * SCALE
            if MASK_KIND == 2:
                score += mask.to(tl.float32) * MASK_SCALE
            score = tl.where(allowed, score, float("-inf"))
            text_matrix = tl.where(tiles[:, None] == tile, score[None, :], text_matrix)

    # Keep the original text cutoff, history selection, fallback and
    # attention accumulation logic, including their causal tile order.
    text = tl.reshape(text_matrix, (SCAN,))
    tile_max = tl.max(text_matrix, 1)
    running = tl.associative_scan(tile_max, 0, _max)
    text_kept = (tile_max > float("-inf")) & (tile_max - running >= LOG_LAMBDA)
    cutoff_bits = tl.full((), 1, tl.uint64) << tiles
    text_mask = tl.reduce(tl.where(text_kept, cutoff_bits, 0), 0, _or)
    wanted = tl.full((), 0, tl.uint64)
    if REPLAY:
        fallback = tl.load(RandomFallback + head)
    else:
        use_history = (positions < N - 1) & (text > float("-inf"))
        use_history &= ((text_mask >> (positions // B)) & 1) != 0
        tile_seen = tl.full((), False, tl.int1)
        if TILE_GATE:
            # A retained text tile can use its aggregate when every earlier
            # text position in it is visible. Partially visible tiles use their rows.
            visual = tl.load(Visual + positions, positions < PROMPT, 0) != 0
            expected = (positions < N - 1) & ~visual
            missing = expected & ~(text > float("-inf"))
            complete = ((tiles + 1) * B <= N - 1) | ((tiles * B < PROMPT) & (N - 1 == PROMPT))
            fully_visible = tl.max(tl.reshape(missing.to(tl.int32), (SCAN // B, B)), 1) == 0
            use_tile = (complete & text_kept & fully_visible) != 0
            tile_offset = head * (CAPACITY // B) + tiles
            from_tile = tl.load(TileLinks + tile_offset, use_tile, 0).to(tl.uint64)
            wanted = tl.reduce(from_tile, 0, _or)
            tile_seen = tl.max(tl.load(TileSeen + tile_offset, use_tile, 0).to(tl.int32), 0) != 0
            use_history &= tl.reshape(tl.broadcast_to(~use_tile[:, None], (SCAN // B, B)), (SCAN,))
        seen = tl.load(Seen + head * CAPACITY + positions, use_history, 0)
        links = tl.load(Links + head * CAPACITY + positions, use_history & seen, 0).to(tl.uint64)
        wanted |= tl.reduce(links, 0, _or)
        fallback = ~tile_seen & (tl.max(seen.to(tl.int32), 0) == 0)

    maximum = tl.full((), float("-inf"), tl.float32)
    joint_max = tl.full((), float("-inf"), tl.float32)
    denominator = tl.full((), 0, tl.float32)
    numerator = tl.full((D,), 0, tl.float32)
    current_links = tl.full((), 0, tl.uint64)
    current_seen = tl.full((), False, tl.int1)
    computed_bits = tl.full((), 0, tl.uint64)
    computed_keys = tl.full((), 0, tl.int32)
    computed_tiles = tl.full((), 0, tl.int32)
    attended = tl.full((), 0, tl.int32)
    for tile in range(tl.cdiv(N, B)):
        col = tile * B + lane
        bit = tl.full((), 1, tl.uint64) << tile
        tile_has_visual = tl.load(Kinds + tile, tile * B < PROMPT, 0) != 0
        # Select the score tile from the on-chip tensor. The global Scores
        # scratch array used by the two-launch decoder is unnecessary.
        row_index = tl.full((1, B), 0, tl.int32) + tile
        text_scores = tl.reshape(tl.gather(text_matrix, row_index, axis=0), (B,))
        visual_scores = tl.full((B,), float("-inf"), tl.float32)
        if tile_has_visual:
            visual_allowed = tl.load(Visual + col, col < PROMPT, 0)
            if MASK_KIND != 0:
                mask = tl.load(Mask + head * mh + col * mk, col < N, 0)
                if MASK_KIND == 1:
                    visual_allowed &= mask
                else:
                    visual_allowed &= mask > MASK_MIN
            has_visual = tl.max(visual_allowed.to(tl.int32), 0) != 0
            current_seen |= has_visual
            compute = visual_allowed
            if REPLAY:
                compute &= tl.load(RandomKeys + head * PROMPT + col, col < PROMPT, 0)
                execute = tl.max(compute.to(tl.int32), 0) != 0
            else:
                execute = has_visual & (fallback | ((wanted & bit) != 0))
            if AUDIT:
                tl.store(Widths + head * PROMPT_TILES + tile, tl.sum(visual_allowed.to(tl.int32), 0))
            if execute:
                k = tl.load(K + kv_head * kh + col[:, None] * ks + dims[None, :],
                            compute[:, None], 0).to(tl.float32)
                visual_scores = tl.sum(k * q[None, :], 1) * SCALE
                if MASK_KIND == 2:
                    visual_scores += mask.to(tl.float32) * MASK_SCALE
                visual_scores = tl.where(compute, visual_scores, float("-inf"))
                if AUDIT:
                    computed_bits |= bit
                    computed_keys += tl.sum(compute.to(tl.int32), 0)
                    computed_tiles += 1
        local_max = tl.max(tl.maximum(text_scores, visual_scores), 0)
        joint_max = tl.maximum(joint_max, local_max)
        # With history, visual tiles use the link mask. The joint BLASST
        # threshold only applies to visuals on fallback heads.
        if fallback & (local_max - joint_max < LOG_LAMBDA):
            visual_scores = tl.full((B,), float("-inf"), tl.float32)
        current_links |= tl.where(tl.max(visual_scores, 0) > float("-inf"), bit, 0)
        text_scores = tl.where((text_mask & bit) != 0, text_scores, float("-inf"))
        score = tl.maximum(text_scores, visual_scores)
        kept_max = tl.max(score, 0)
        if kept_max > float("-inf"):
            updated_max = tl.maximum(maximum, kept_max)
            alpha = _exp(maximum - updated_max, EXP2)
            p = _exp(score - updated_max, EXP2)
            v = tl.load(V + kv_head * vh + col[:, None] * vs + dims[None, :],
                        (score > float("-inf"))[:, None], 0).to(tl.float32)
            numerator = numerator * alpha + tl.sum(p[:, None] * v, 0)
            denominator = denominator * alpha + tl.sum(p, 0)
            maximum = updated_max
            if AUDIT:
                attended += 1
    tl.store(Out + head * D + dims, numerator / tl.where(denominator > 0, denominator, 1.0))
    _store_decode_history(Links, Seen, TileLinks, TileSeen, N, head, current_links, current_seen,
                          CAPACITY, B, TILE_GATE)
    if AUDIT:
        tl.store(Audit + head * 5, computed_bits)
        tl.store(Audit + head * 5 + 1, fallback)
        tl.store(Audit + head * 5 + 2, computed_keys)
        tl.store(Audit + head * 5 + 3, computed_tiles)
        tl.store(Audit + head * 5 + 4, attended)


_FUSED_CONFIGS = [
    triton.Config({}, num_warps=warps, num_stages=stages)
    for warps in (4, 8) for stages in (1, 2, 3)
]
_decode_fused_tuned = triton.autotune(
    _FUSED_CONFIGS,
    key=["SCAN", "D", "GROUP", "MASK_KIND", "AUDIT", "REPLAY", "EXP2", "TILE_GATE"],
)(_decode_fused)


class FusedTritonGuidedAttention(TritonGuidedAttention):
    """Reuse guided prefill and replace the ordinary two-launch decoder."""

    def __init__(self, *args, kv_splits=1, **kwargs):
        if kv_splits != 1:
            raise ValueError("The standalone fused decoder requires one KV split")
        super().__init__(*args, kv_splits=1, **kwargs)

    def _initialize(self, query):
        super()._initialize(query)
        # The base initializes shared prefill/decode state, including its
        # score scratch buffer. Release that unused buffer immediately.
        del self.scores

    def __call__(self, *, layer, phase, query, key, value, attention_mask, scaling):
        if phase == "prefill":
            return super().__call__(
                layer=layer, phase=phase, query=query, key=key, value=value,
                attention_mask=attention_mask, scaling=scaling,
            )
        if phase != "decode":
            raise ValueError("Expected prefill or decode")
        if not ((query.is_cuda or triton.knobs.runtime.interpret)
                and query.shape[0] == 1 and query.dtype in (torch.float16, torch.bfloat16)
                and key.dtype == value.dtype == query.dtype and query.shape[-1] in (64, 128)
                and query.stride(-1) == key.stride(-1) == value.stride(-1) == 1):
            raise ValueError("Fused decode requires batch-one CUDA FP16/BF16 QKV with head size 64 or 128")
        if not 0 <= layer < len(self.lengths):
            raise ValueError("Fused decode requires indexed language layers")

        heads, rows, dim = query.shape[1:]
        n = key.shape[-2]
        if not (rows == 1 and self.prompt < n <= self.max_length and self.lengths[layer] == n - 1):
            raise ValueError("Fused decode requires an append-only KV cache")

        group = heads // key.shape[1]
        (mask, mh, mq, mk), mask_min, mask_kind = _mask_arguments(attention_mask, query, n)
        score_scale = scaling * self.score_scale
        out = torch.empty((1, rows, heads, dim), device=query.device, dtype=query.dtype)
        step = n - self.prompt - 1
        random_keys, random_fallback = (out, out) if self.decode_replay is None else self._random_decode_keys(
            layer, step, mask, mask_min, mask_kind,
        )
        audit = self.decode_audit[layer, step] if self.audit else out
        kernel = _decode_fused_tuned if self.autotune else _decode_fused
        schedule = {} if self.autotune else {"num_warps": 8}
        kernel[(heads,)](
            query, key, value, out, self.visual_gpu, self.kinds,
            self.links[layer], self.seen[layer], mask, random_keys, random_fallback,
            audit, self.widths[layer, step] if self.audit else out,
            self.tile_links[layer], self.tile_seen[layer], n, self.prompt, query.stride(1),
            *key.stride()[1:3], *value.stride()[1:3], mh, mk, score_scale, self.lambdas[1], mask_min,
            self.score_scale, group, dim, self.capacity, mask_kind, TILE,
            triton.next_power_of_2(max(TILE, n)), self.audit, self.decode_replay is not None,
            self.prompt_tiles, self.exp2, self.tile_gate, **schedule,
        )
        self.lengths[layer] = n
        return out
