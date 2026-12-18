# SPDX-License-Identifier: Apache-2.0
"""CUDA inference for the visual-query prefill and T→V decode gates."""
import math

import torch
import triton
import triton.language as tl

from binary_phase_controls import DecodeBudgets, GUIDED_KV_SPLIT_MIN_TOKENS


TILE = 128
MAX_TILES = 64
LOG2E = math.log2(math.e)


@triton.jit
def _or(a, b):
    return a | b


@triton.jit
def _max(a, b):
    return tl.maximum(a, b)


@triton.jit
def _exp(value, EXP2: tl.constexpr):
    if EXP2:
        return tl.math.exp2(value)
    return tl.exp(value)


@triton.jit
def _prefill_tile(K, V, Visual, Votes, Mask, q, row, q_text, dropped, query_allowed,
                  maximum, denominator, numerator, history, seen, attended, kind, tile, kv_head, head, has_text,
                  N, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN,
                  MASK_SCALE: tl.constexpr, PROMPT_TILES: tl.constexpr, TILE_GATE: tl.constexpr,
                  D: tl.constexpr, MASK_KIND: tl.constexpr, B: tl.constexpr, REPLAY: tl.constexpr,
                  EXP2: tl.constexpr, DIAGONAL: tl.constexpr):
    """Add one K/V tile to the running softmax. Earlier tiles are always full and causal."""
    col = tile * B + tl.arange(0, B)
    dims = tl.arange(0, D)
    k_ptrs = K + kv_head * kh + dims[:, None] + col[None, :] * ks
    if DIAGONAL:
        k = tl.load(k_ptrs, col[None, :] < N, 0)
        allowed = query_allowed[:, None] & (col[None, :] < N) & (col[None, :] <= row[:, None])
    else:
        k = tl.load(k_ptrs)
        allowed = query_allowed[:, None]
    if not TILE_GATE:
        k_visual = tl.load(Visual + col, col < N, 0)
        allowed = allowed & ~(dropped[:, None] & k_visual[None, :])
    scores = tl.dot(q, k) * SCALE
    if MASK_KIND != 0:
        mask = tl.load(Mask + head * mh + row[:, None] * mq + col[None, :] * mk,
                       (row[:, None] < N) & (col[None, :] < N), 0)
        if MASK_KIND == 1:
            allowed = allowed & mask
        else:
            allowed = allowed & (mask > MASK_MIN)
            scores += mask.to(tl.float32) * MASK_SCALE
    scores = tl.where(allowed, scores, float("-inf"))
    local_max = tl.max(scores, 1)
    updated_max = tl.maximum(maximum, local_max)
    safe_max = tl.where(updated_max == float("-inf"), 0.0, updated_max)
    if has_text & (kind != 0):
        if TILE_GATE:
            # Only tiles mixing text and images need the per-position lookup.
            k_visual = tl.load(Visual + col, (col < N) & (kind == 1), 0) | (kind == 2)
        text_to_visual = q_text[:, None] & k_visual[None, :] & (scores > float("-inf"))
        retains_key = text_to_visual & (scores - safe_max[:, None] >= LOG_LAMBDA)
        if not REPLAY:
            if TILE_GATE:
                # Votes come from history after the loop. Eligibility is known before
                # launch unless an attention mask can hide text-to-visual pairs.
                if MASK_KIND != 0:
                    eligible = tl.sum(tl.sum(text_to_visual.to(tl.int32), 1), 0) > 0
                    tl.atomic_add(Votes + PROMPT_TILES + tile, 1, eligible, sem="relaxed")
            else:
                key_vote = tl.max(retains_key.to(tl.int32), 0)
                tl.atomic_or(Votes + col, 1, (col < N) & (key_vote != 0), sem="relaxed")
        history |= tl.where(tl.max(retains_key.to(tl.int32), 1) != 0,
                            tl.full((), 1, tl.uint64) << tile, 0)
        seen |= tl.max(text_to_visual.to(tl.int32), 1) != 0
    # BLASST keeps this key tile when any active query row passes the cutoff.
    keep = (local_max > float("-inf")) & (local_max - safe_max >= LOG_LAMBDA)
    if tl.max(keep.to(tl.int32), 0) != 0:
        p = _exp(scores - safe_max[:, None], EXP2)
        alpha = _exp(maximum - safe_max, EXP2)
        v_ptrs = V + kv_head * vh + col[:, None] * vs + dims[None, :]
        if DIAGONAL:
            v = tl.load(v_ptrs, col[:, None] < N, 0)
        else:
            v = tl.load(v_ptrs)
        numerator = tl.dot(p.to(v.dtype), v, numerator * alpha[:, None])
        denominator = denominator * alpha + tl.sum(p, 1)
        attended += 1
    return updated_max, denominator, numerator, history, seen, attended


@triton.jit
def _prefill_rows(Q, K, V, Out, Visual, Kinds, Votes, Links, Seen, TileLinks, TileSeen, Mask, Audit,
                  row, q_visual, dropped, active, head, q_tile, has_text,
                  N, qh, qs, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN,
                  MASK_SCALE: tl.constexpr, PROMPT_TILES: tl.constexpr, TILE_GATE: tl.constexpr,
                  HEADS: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr,
                  CAPACITY: tl.constexpr, MASK_KIND: tl.constexpr, B: tl.constexpr, Q_SIZE: tl.constexpr,
                  AUDIT: tl.constexpr, REPLAY: tl.constexpr, EXP2: tl.constexpr):
    kv_head = head // GROUP
    dims = tl.arange(0, D)
    q_text = ~q_visual & (row < N)
    has_kept_row = True
    if not TILE_GATE:
        has_kept_row = tl.sum(((row < N) & ~dropped).to(tl.int32), 0) > 0
    maximum = tl.full((Q_SIZE,), float("-inf"), tl.float32)
    denominator = tl.full((Q_SIZE,), 0, tl.float32)
    numerator = tl.full((Q_SIZE, D), 0, tl.float32)
    history = tl.full((Q_SIZE,), 0, tl.uint64)
    seen = tl.full((Q_SIZE,), False, tl.int1)
    bypassed = tl.full((), 0, tl.int32)
    attended = tl.full((), 0, tl.int32)

    if active:
        query_allowed = row < N
        if TILE_GATE:
            query_allowed &= dropped == 0
        q = tl.load(Q + head * qh + row[:, None] * qs + dims[None, :], query_allowed[:, None], 0)
        # As in ModelOpt, retain Q on chip and update the softmax as each K/V tile streams past.
        for tile in range(q_tile):
            kind = tl.load(Kinds + tile)
            if TILE_GATE:
                maximum, denominator, numerator, history, seen, attended = _prefill_tile(
                    K, V, Visual, Votes, Mask, q, row, q_text, dropped, query_allowed,
                    maximum, denominator, numerator, history, seen, attended, kind, tile, kv_head, head, has_text,
                    N, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN, MASK_SCALE, PROMPT_TILES,
                    TILE_GATE, D, MASK_KIND, B, REPLAY, EXP2, False,
                )
            else:
                # Our gate can reject the entire tile before K is loaded or QK is issued.
                if has_kept_row | (kind != 2):
                    maximum, denominator, numerator, history, seen, attended = _prefill_tile(
                        K, V, Visual, Votes, Mask, q, row, q_text, dropped, query_allowed,
                        maximum, denominator, numerator, history, seen, attended, kind, tile, kv_head, head, has_text,
                        N, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN, MASK_SCALE, PROMPT_TILES,
                        TILE_GATE, D, MASK_KIND, B, REPLAY, EXP2, False,
                    )
                elif AUDIT:
                    bypassed += 1
        # Only the last tile needs causal and end-of-prompt checks.
        kind = tl.load(Kinds + q_tile)
        if TILE_GATE:
            maximum, denominator, numerator, history, seen, attended = _prefill_tile(
                K, V, Visual, Votes, Mask, q, row, q_text, dropped, query_allowed,
                maximum, denominator, numerator, history, seen, attended, kind, q_tile, kv_head, head, has_text,
                N, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN, MASK_SCALE, PROMPT_TILES,
                TILE_GATE, D, MASK_KIND, B, REPLAY, EXP2, True,
            )
        else:
            if has_kept_row | (kind != 2):
                maximum, denominator, numerator, history, seen, attended = _prefill_tile(
                    K, V, Visual, Votes, Mask, q, row, q_text, dropped, query_allowed,
                    maximum, denominator, numerator, history, seen, attended, kind, q_tile, kv_head, head, has_text,
                    N, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN, MASK_SCALE, PROMPT_TILES,
                    TILE_GATE, D, MASK_KIND, B, REPLAY, EXP2, True,
                )
            elif AUDIT:
                bypassed += 1
    elif AUDIT:
        bypassed = q_tile + 1
    result = numerator / tl.where(denominator > 0, denominator, 1.0)[:, None]
    tl.store(Out + (row[:, None] * HEADS + head) * D + dims[None, :], result, row[:, None] < N)
    tl.store(Links + head * CAPACITY + row, history, row < N)
    tl.store(Seen + head * CAPACITY + row, seen, row < N)
    if TILE_GATE:
        tile_offset = head * (CAPACITY // B) + q_tile
        tile_history = tl.reduce(history, 0, _or)
        tl.store(TileLinks + tile_offset, tile_history)
        tl.store(TileSeen + tile_offset, tl.max(seen.to(tl.int32), 0) != 0)
        if not REPLAY:
            # History bit t means a text row kept visual tile t: this head and query tile's vote.
            if has_text:
                key_tiles = tl.arange(0, CAPACITY // B)
                voted = (tile_history & (tl.full((CAPACITY // B,), 1, tl.uint64) << key_tiles)) != 0
                tl.atomic_add(Votes + key_tiles, 1, voted & (key_tiles < PROMPT_TILES), sem="relaxed")
    if AUDIT:
        tl.store(Audit + head * tl.num_programs(1) + q_tile, bypassed)
        tl.store(Audit + (HEADS + head) * tl.num_programs(1) + q_tile, attended)


@triton.jit
def _prefill(Q, K, V, Out, Visual, Kinds, Previous, Eligible, Votes, Links, Seen, TileLinks, TileSeen, Mask, Audit,
             N, qh, qs, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN, MASK_SCALE: tl.constexpr,
             MIN_VOTE, PROMPT_TILES: tl.constexpr, TILE_GATE: tl.constexpr,
             HEADS: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr,
             CAPACITY: tl.constexpr, FIRST: tl.constexpr, MASK_KIND: tl.constexpr,
             B: tl.constexpr, AUDIT: tl.constexpr, REPLAY: tl.constexpr, EXP2: tl.constexpr):
    head = tl.program_id(0)
    q_tile = tl.program_id(1)
    lane = tl.arange(0, B)
    row = q_tile * B + lane
    q_visual = tl.load(Visual + row, row < N, 0) != 0
    query_kind = tl.load(Kinds + q_tile)
    has_text = query_kind != 2
    dropped = tl.full((B,), False, tl.int1)
    active = tl.full((), True, tl.int1)
    compact = tl.full((), False, tl.int1)
    if not FIRST:
        if TILE_GATE:
            if REPLAY:
                drop_tile = tl.load(Previous + q_tile) == 0
            else:
                votes = tl.load(Previous + q_tile)
                if MASK_KIND == 0:
                    eligible = tl.load(Eligible + q_tile)
                else:
                    eligible = tl.load(Previous + PROMPT_TILES + q_tile)
                # Drop a tile that no text tile kept in any head. MIN_VOTE > 0 also drops weakly supported tiles.
                few_votes = (votes == 0) | (votes.to(tl.float32) < MIN_VOTE * eligible.to(tl.float32))
                drop_tile = (eligible > 0) & few_votes
            dropped = q_visual & (drop_tile != 0)
            active = has_text | ~drop_tile
            if B >= 32:
                text_count = tl.sum(((row < N) & ~q_visual).to(tl.int32), 0)
                compact = (query_kind == 1) & drop_tile & (text_count <= B // 2)
        else:
            dropped = q_visual & (tl.load(Previous + row, row < N, 0) == 0)
    if TILE_GATE and not FIRST and B >= 32 and compact:
        # Run the remaining text queries as a smaller tensor-core block. Keep
        # their original positions for causal masks, KV addressing and history.
        dims = tl.arange(0, D)
        zero_rows = dropped != 0
        tl.store(Out + (row[:, None] * HEADS + head) * D + dims[None, :], 0, zero_rows[:, None])
        tl.store(Links + head * CAPACITY + row, 0, zero_rows)
        tl.store(Seen + head * CAPACITY + row, False, zero_rows)
        sorted_rows = tl.sort(tl.where(~q_visual & (row < N), row, N), descending=False)
        text_rows = tl.gather(sorted_rows, tl.arange(0, B // 2), 0)
        inactive = tl.full((B // 2,), False, tl.int1)
        _prefill_rows(Q, K, V, Out, Visual, Kinds, Votes, Links, Seen, TileLinks, TileSeen, Mask, Audit,
                      text_rows, inactive, inactive, True, head, q_tile, has_text,
                      N, qh, qs, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN,
                      MASK_SCALE, PROMPT_TILES, TILE_GATE, HEADS, GROUP, D, CAPACITY, MASK_KIND,
                      B, B // 2, AUDIT, REPLAY, EXP2)
    else:
        _prefill_rows(Q, K, V, Out, Visual, Kinds, Votes, Links, Seen, TileLinks, TileSeen, Mask, Audit,
                      row, q_visual, dropped, active, head, q_tile, has_text,
                      N, qh, qs, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN,
                      MASK_SCALE, PROMPT_TILES, TILE_GATE, HEADS, GROUP, D, CAPACITY, MASK_KIND,
                      B, B, AUDIT, REPLAY, EXP2)

@triton.jit
def _decode_text(Q, K, Scores, Visual, Kinds, Mask, N, PROMPT, qh, kh, ks, mh, mk,
                 SCALE, MASK_MIN, MASK_SCALE: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr, CAPACITY: tl.constexpr,
                 MASK_KIND: tl.constexpr, B: tl.constexpr):
    head = tl.program_id(0)
    tile = tl.program_id(1)
    col = tile * B + tl.arange(0, B)
    dims = tl.arange(0, D)
    score = tl.full((B,), float("-inf"), tl.float32)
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
        q = tl.load(Q + head * qh + dims).to(tl.float32)
        k = tl.load(K + (head // GROUP) * kh + col[:, None] * ks + dims[None, :],
                    allowed[:, None], 0).to(tl.float32)
        score = tl.sum(k * q[None, :], 1) * SCALE
        if MASK_KIND == 2:
            score += mask.to(tl.float32) * MASK_SCALE
        score = tl.where(allowed, score, float("-inf"))
    tl.store(Scores + head * CAPACITY + col, score, col < N)


@triton.jit
def _store_decode_history(Links, Seen, TileLinks, TileSeen, N, head, links, seen,
                          CAPACITY: tl.constexpr, B: tl.constexpr, TILE_GATE: tl.constexpr):
    tl.store(Links + head * CAPACITY + N - 1, links)
    tl.store(Seen + head * CAPACITY + N - 1, seen)
    if TILE_GATE:
        if N % B == 0:
            lane = tl.arange(0, B)
            offset = head * CAPACITY + N - B + lane
            prior = tl.load(Links + offset, lane < B - 1, 0).to(tl.uint64)
            prior_seen = tl.load(Seen + offset, lane < B - 1, 0)
            tile_offset = head * (CAPACITY // B) + (N - 1) // B
            tl.store(TileLinks + tile_offset, links | tl.reduce(prior, 0, _or))
            tl.store(TileSeen + tile_offset, seen | (tl.max(prior_seen.to(tl.int32), 0) != 0))


@triton.jit
def _decode_attend(Q, K, V, Scores, Out, Visual, Kinds, Links, Seen, Mask, RandomKeys, RandomFallback,
                   Audit, Widths, Partial, PartialMetadata,
                   TileLinks, TileSeen, N, PROMPT, qh, kh, ks, vh, vs, mh, mk, SCALE, LOG_LAMBDA, MASK_MIN, MASK_SCALE: tl.constexpr,
                   GROUP: tl.constexpr, D: tl.constexpr, CAPACITY: tl.constexpr,
                   MASK_KIND: tl.constexpr, B: tl.constexpr, SCAN: tl.constexpr,
                   AUDIT: tl.constexpr, REPLAY: tl.constexpr, PROMPT_TILES: tl.constexpr,
                   EXP2: tl.constexpr, SPLITS: tl.constexpr, TILE_GATE: tl.constexpr):
    head = tl.program_id(0)
    kv_head = head // GROUP
    positions = tl.arange(0, SCAN)
    tiles = tl.arange(0, SCAN // B)
    text = tl.load(Scores + head * CAPACITY + positions, positions < N, float("-inf"))
    tile_max = tl.max(tl.reshape(text, (SCAN // B, B)), 1)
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

    lane = tl.arange(0, B)
    dims = tl.arange(0, D)
    q = tl.load(Q + head * qh + dims).to(tl.float32)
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
    begin = 0
    end = tl.cdiv(N, B)
    if SPLITS > 1:
        split = tl.program_id(1)
        width = tl.cdiv(end, SPLITS)
        begin = tl.where(fallback, 0, split * width)
        # The fallback BLASST cutoff depends on earlier tiles' joint running maximum.
        end = tl.where(fallback, tl.where(split == 0, end, 0), tl.minimum(begin + width, end))
    for tile in range(begin, end):
        col = tile * B + lane
        bit = tl.full((), 1, tl.uint64) << tile
        tile_has_visual = tl.load(Kinds + tile, tile * B < PROMPT, 0) != 0
        text_scores = tl.load(Scores + head * CAPACITY + col, col < N, float("-inf"))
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
    if SPLITS == 1:
        tl.store(Out + head * D + dims, numerator / tl.where(denominator > 0, denominator, 1.0))
        _store_decode_history(Links, Seen, TileLinks, TileSeen, N, head, current_links, current_seen,
                              CAPACITY, B, TILE_GATE)
        if AUDIT:
            tl.store(Audit + head * 5, computed_bits)
            tl.store(Audit + head * 5 + 1, fallback)
            tl.store(Audit + head * 5 + 2, computed_keys)
            tl.store(Audit + head * 5 + 3, computed_tiles)
            tl.store(Audit + head * 5 + 4, attended)
    else:
        part = head * SPLITS + split
        tl.store(Partial + part * (D + 2) + dims, numerator)
        tl.store(Partial + part * (D + 2) + D, maximum)
        tl.store(Partial + part * (D + 2) + D + 1, denominator)
        tl.store(PartialMetadata + part * 7, current_links)
        tl.store(PartialMetadata + part * 7 + 1, current_seen)
        if AUDIT:
            tl.store(PartialMetadata + part * 7 + 2, computed_bits)
            tl.store(PartialMetadata + part * 7 + 3, fallback)
            tl.store(PartialMetadata + part * 7 + 4, computed_keys)
            tl.store(PartialMetadata + part * 7 + 5, computed_tiles)
            tl.store(PartialMetadata + part * 7 + 6, attended)


@triton.jit
def _merge_decode(Partial, Metadata, Out, Links, Seen, TileLinks, TileSeen, Audit, N,
                  D: tl.constexpr, CAPACITY: tl.constexpr, AUDIT: tl.constexpr,
                  EXP2: tl.constexpr, SPLITS: tl.constexpr, B: tl.constexpr, TILE_GATE: tl.constexpr):
    head = tl.program_id(0)
    part = head * SPLITS + tl.arange(0, SPLITS)
    dims = tl.arange(0, D)
    maximum = tl.load(Partial + part * (D + 2) + D)
    largest = tl.max(maximum, 0)
    scale = _exp(maximum - tl.where(largest > float("-inf"), largest, 0.0), EXP2)
    denominator = tl.sum(tl.load(Partial + part * (D + 2) + D + 1) * scale, 0)
    numerator = tl.load(Partial + part[:, None] * (D + 2) + dims[None, :])
    result = tl.sum(numerator * scale[:, None], 0) / tl.where(denominator > 0, denominator, 1.0)
    tl.store(Out + head * D + dims, result)
    links = tl.reduce(tl.load(Metadata + part * 7).to(tl.uint64), 0, _or)
    seen = tl.max(tl.load(Metadata + part * 7 + 1).to(tl.int32), 0) != 0
    _store_decode_history(Links, Seen, TileLinks, TileSeen, N, head, links, seen, CAPACITY, B, TILE_GATE)
    if AUDIT:
        tl.store(Audit + head * 5, tl.reduce(tl.load(Metadata + part * 7 + 2).to(tl.uint64), 0, _or))
        tl.store(Audit + head * 5 + 1, tl.load(Metadata + head * SPLITS * 7 + 3))
        tl.store(Audit + head * 5 + 2, tl.sum(tl.load(Metadata + part * 7 + 4), 0))
        tl.store(Audit + head * 5 + 3, tl.sum(tl.load(Metadata + part * 7 + 5), 0))
        tl.store(Audit + head * 5 + 4, tl.sum(tl.load(Metadata + part * 7 + 6), 0))


_PIPELINE_CONFIGS = [triton.Config({}, num_warps=warps, num_stages=stages)
                     for warps in (4, 8) for stages in (1, 2, 3)]
_prefill_tuned = triton.autotune(
    _PIPELINE_CONFIGS, key=["CAPACITY", "D", "GROUP", "FIRST", "MASK_KIND", "AUDIT", "REPLAY", "EXP2", "TILE_GATE"],
    reset_to_zero=["Votes"],
)(_prefill)
_decode_text_tuned = triton.autotune(
    [triton.Config({}, num_warps=warps) for warps in (2, 4, 8)],
    key=["CAPACITY", "D", "GROUP", "MASK_KIND", "MASK_SCALE"],
)(_decode_text)
_decode_attend_tuned = triton.autotune(
    _PIPELINE_CONFIGS, key=["SCAN", "D", "GROUP", "MASK_KIND", "AUDIT", "REPLAY", "EXP2", "SPLITS", "TILE_GATE"],
)(_decode_attend)


def _mask_arguments(mask, query, length):
    if mask is None:
        return (query, 0, 0, 0), 0.0, 0
    if (mask.ndim != 4 or mask.shape[0] != 1 or mask.shape[1] not in (1, query.shape[1])
            or mask.shape[-2] not in (1, query.shape[-2]) or mask.shape[-1] < length):
        raise ValueError("Triton guided attention requires a broadcastable batch-one attention mask")
    h = mask.stride(1) if mask.shape[1] > 1 else 0
    q = mask.stride(2) if mask.shape[-2] > 1 else 0
    return (mask, h, q, mask.stride(3)), (0.0 if mask.dtype == torch.bool else torch.finfo(mask.dtype).min), (
        1 if mask.dtype == torch.bool else 2
    )


def _eligible_tile_votes(visual, heads):
    """Count the text query tiles that causally see each visual key tile, over all heads."""
    tiles = triton.cdiv(len(visual), TILE)
    position = torch.arange(len(visual))
    tile = position // TILE
    last_text = torch.full((tiles,), -1).scatter_reduce(
        0, tile[~visual], position[~visual], reduce="amax")
    first_visual = torch.full((tiles,), len(visual)).scatter_reduce(
        0, tile[visual], position[visual], reduce="amin")
    has_text = (last_text >= 0).int()
    later_text_tiles = has_text.sum() - has_text.cumsum(0)
    same_tile = (last_text > first_visual).int()
    return (heads * (first_visual < len(visual)) * (later_text_tiles + same_tile)).int()


class TritonGuidedAttention:
    """One prompt's packed history and previous-layer visual votes.

    tile_vote_fraction: None gates single visual rows. 0 gates whole visual query tiles that
    got no text vote in any head. A larger value also gates tiles below that vote fraction.
    """

    def __init__(self, visual, layers, decode_tokens, prefill_lambda, decode_lambda,
                 *, audit=False, prefill_replay=None, decode_replay=None,
                 autotune=False, exp2=False, kv_splits=1, tile_vote_fraction=None):
        self.visual = visual.cpu().bool()
        if tile_vote_fraction is not None and not 0.0 <= tile_vote_fraction <= 1.0:
            raise ValueError("tile_vote_fraction must be between 0 and 1")
        self.tile_vote_fraction = tile_vote_fraction
        self.tile_gate = tile_vote_fraction is not None
        self.prompt_tiles = triton.cdiv(len(visual), TILE)
        self.prompt = len(visual)
        self.max_length = self.prompt + decode_tokens - 1
        if self.max_length > MAX_TILES * TILE:
            raise ValueError("Triton guided attention supports up to 8,192 prompt plus decode-cache positions")
        self.capacity = triton.next_power_of_2(max(TILE, self.max_length))
        self.lengths = [0] * layers
        self.autotune = autotune and not triton.knobs.runtime.interpret
        self.exp2 = exp2
        self.score_scale = LOG2E if exp2 else 1.0
        log = math.log2 if exp2 else math.log
        self.lambdas = log(prefill_lambda), log(decode_lambda)
        if kv_splits not in (1, 2, 4, 8):
            raise ValueError("guided KV split count must be 1, 2, 4, or 8")
        self.kv_splits = kv_splits
        self.audit = audit
        self.prefill_replay = prefill_replay
        self.replay_tiles = None
        if self.tile_gate and prefill_replay is not None:
            self.replay_tiles = {}
            visual_positions = set(self.visual.nonzero().flatten().tolist())
            for layer, rows in prefill_replay.items():
                tiles = {position // TILE for position in rows}
                if not (0 <= layer < layers) or (layer == 0 and rows) or set(rows) != {
                    position for position in visual_positions if position // TILE in tiles
                }:
                    raise ValueError("Tile gate replay must drop all visual rows of each selected tile")
                self.replay_tiles[layer] = sorted(tiles)
        self.decode_replay = decode_replay

    def _initialize(self, query):
        device = query.device
        self.visual_gpu = self.visual.to(device)
        padded = torch.nn.functional.pad(self.visual, (0, -self.prompt % TILE)).reshape(-1, TILE)
        counts = padded.sum(1)
        sizes = (self.prompt - torch.arange(len(counts)) * TILE).clamp(max=TILE)
        self.kinds = ((counts > 0).int() + (counts == sizes).int()).to(device)
        heads = query.shape[1]
        self.eligible = _eligible_tile_votes(self.visual, heads).to(device) if self.tile_gate else self.kinds
        vote_width = 2 * self.prompt_tiles if self.tile_gate else self.prompt
        self.votes = torch.zeros((len(self.lengths) + 1, vote_width), device=device, dtype=torch.int32).unbind(0)
        if self.prefill_replay is not None:
            replay_width = self.prompt_tiles if self.tile_gate else self.prompt
            keep = torch.ones((len(self.lengths), replay_width), dtype=torch.int32)
            replay = self.replay_tiles if self.tile_gate else self.prefill_replay
            for layer, dropped in replay.items():
                keep[layer, dropped] = 0
            self.replay_votes = keep.to(device).unbind(0)
        shape = (len(self.lengths), heads, self.capacity)
        self.links = torch.empty(shape, device=device, dtype=torch.int64).unbind(0)
        self.seen = torch.empty(shape, device=device, dtype=torch.bool).unbind(0)
        if self.tile_gate:
            tile_shape = (len(self.lengths), heads, self.capacity // TILE)
            self.tile_links = torch.empty(tile_shape, device=device, dtype=torch.int64).unbind(0)
            self.tile_seen = torch.empty(tile_shape, device=device, dtype=torch.bool).unbind(0)
        else:
            self.tile_links, self.tile_seen = self.links, self.seen
        self.scores = torch.empty((heads, self.capacity), device=device, dtype=torch.float32)
        if self.kv_splits > 1 and self.max_length >= GUIDED_KV_SPLIT_MIN_TOKENS:
            self.partial = torch.empty((heads, self.kv_splits, query.shape[-1] + 2), device=device,
                                       dtype=torch.float32)
            self.partial_metadata = torch.empty((heads, self.kv_splits, 7), device=device, dtype=torch.int64)
        if self.audit:
            layers = len(self.lengths)
            steps = self.max_length - self.prompt
            tiles = triton.cdiv(self.prompt, TILE)
            self.prefill_audit = torch.empty((layers, 2, heads, tiles), dtype=torch.int32, device=device)
            self.decode_audit = torch.empty((layers, steps, heads, 5), dtype=torch.int64, device=device)
            self.widths = torch.zeros((layers, steps, heads, tiles), dtype=torch.int16, device=device)
            self.visual_positions = self.visual.nonzero().flatten()
            self.visual_tiles, self.visual_columns = torch.unique(self.visual_positions // TILE, return_inverse=True)
            if self.decode_replay is not None:
                self.replay_positions = self.visual_positions.to(device)
                self.replay_columns = self.visual_columns.to(device)
                self.replay_keys = torch.zeros((heads, self.prompt), dtype=torch.bool, device=device)
                self.replay_tile_shape = torch.empty((heads, len(self.visual_tiles)), dtype=torch.bool, device=device)
                self.replay_expected_counts = torch.empty((layers, steps, heads), dtype=torch.int32, device=device)

    def _random_decode_keys(self, layer, step, mask, mask_min, mask_kind):
        heads = self.replay_keys.shape[0]
        if mask_kind:
            visible = mask[0, :, -1].index_select(1, self.replay_positions).expand(heads, -1)
            if mask_kind == 2:
                visible = visible > mask_min
        else:
            visible = torch.ones((heads, len(self.visual_positions)), dtype=torch.bool, device=self.replay_keys.device)
        keys, fallback = self.decode_replay.select_keys(
            layer, visible, self.replay_columns, self.replay_tile_shape, None,
        )
        self.replay_keys.index_copy_(1, self.replay_positions, keys)
        self.replay_expected_counts[layer, step] = keys.sum(1)
        return self.replay_keys, fallback

    def tile_votes(self, layer):
        """Votes and eligible observations this layer recorded for each key tile."""
        votes, eligible = self.votes[layer + 1].chunk(2)
        return votes, eligible if self.prefill_mask_kind else self.eligible

    def audit_result(self):
        """Return skip counters and the exact guided budgets for the random arm."""
        drops = self.prefill_replay
        positions = self.visual_positions.tolist()
        if drops is None:
            if self.tile_gate:
                voted = [torch.cat(self.tile_votes(layer)).cpu() for layer in range(len(self.lengths) - 1)]
            else:
                voted = torch.stack(self.votes[1:-1]).cpu() if len(self.lengths) > 1 else []
            drops = {0: []}
            for layer, row in enumerate(voted, start=1):
                if self.tile_gate:
                    counts, eligible = row.chunk(2)
                    few_votes = (counts == 0) | (counts.float() < self.tile_vote_fraction * eligible.float())
                    dropped = (eligible > 0) & few_votes
                    dropped = dropped.repeat_interleave(TILE)[:self.prompt]
                else:
                    dropped = ~row.bool()
                drops[layer] = (self.visual & dropped).nonzero().flatten().tolist()
        ranks = {position: rank for rank, position in enumerate(positions, start=1)}
        _, _, heads, tiles = self.prefill_audit.shape
        vv_pairs = len(positions) * (len(positions) + 1) // 2
        prefill = dict(
            visual_query_tokens=len(positions) * len(self.lengths),
            visual_query_tokens_gateable=len(positions) * (len(self.lengths) - 1),
            visual_query_tokens_selected=len(positions) * len(self.lengths) - sum(map(len, drops.values())),
            vv_pairs=vv_pairs * len(self.lengths),
            vv_pairs_bypassed=sum(ranks[position] for rows in drops.values() for position in rows),
            triton_prefill_qk_tiles=tiles * (tiles + 1) // 2 * len(self.lengths) * heads,
            triton_prefill_qk_tiles_bypassed=int(self.prefill_audit[:, 0].sum()),
        )
        if self.tile_gate:
            dropped_tiles = [{position // TILE for position in rows} for rows in drops.values()]
            text_counts = [int((~chunk).sum()) for chunk in self.visual.split(TILE)]
            pure_visual = {tile for tile, count in enumerate(text_counts) if count == 0}
            text_prefix = (~self.visual).cumsum(0)
            prefill.update(
                triton_prefill_visual_query_tiles=len(pure_visual) * len(self.lengths),
                triton_prefill_visual_query_tiles_skipped=sum(len(pure_visual & tiles) for tiles in dropped_tiles),
                triton_prefill_half_height_qk_tiles=heads * sum(
                    tile + 1 for tiles in dropped_tiles for tile in tiles if 0 < text_counts[tile] <= TILE // 2
                ) if TILE >= 32 else 0,
                vt_pairs=int(text_prefix[self.visual].sum()) * len(self.lengths),
                vt_pairs_bypassed=sum(int(text_prefix[rows].sum()) for rows in drops.values()),
            )
        steps = self.lengths[0] - self.prompt
        observed = self.decode_audit[:, :steps].cpu()
        widths = self.widths[:, :steps, :, self.visual_tiles.to(self.widths.device)].cpu()
        computed = observed[..., 2]
        budgets = self.decode_replay
        if budgets is None:
            packed = observed[..., 0]
            chosen = (packed[..., None] >> self.visual_tiles & 1).bool()
            if not torch.equal((widths * chosen).sum(-1), computed):
                raise RuntimeError("Triton guided decode audit found inconsistent visual key counts")
            budgets = DecodeBudgets()
            for layer in range(len(self.lengths)):
                budgets.steps[layer] = list(zip(widths[layer].tolist(), chosen[layer].tolist(),
                                                observed[layer, ..., 1].bool().tolist()))
        elif not torch.equal(self.replay_expected_counts[:, :steps].cpu(), computed):
            raise RuntimeError("Triton random decode did not compute the requested visual key budget")
        visible = int(widths.sum())
        eligible_tiles = int((widths > 0).sum())
        decode = dict(
            decode_head_steps=computed.numel(),
            decode_link_fallback_heads=int(observed[..., 1].sum()),
            decode_visual_tiles=eligible_tiles,
            decode_visual_tiles_bypassed=eligible_tiles - int(observed[..., 3].sum()),
            decode_visual_keys=visible,
            decode_visual_keys_bypassed=visible - int(computed.sum()),
        )
        # BLASST's sparsity: tiles that never reach softmax and V, whether the gate or the cutoff skipped them.
        decode_tiles = observed.shape[0] * heads * sum(
            triton.cdiv(self.prompt + step, TILE) for step in range(1, steps + 1)
        )
        attention_tiles = dict(
            prefill_tiles=prefill["triton_prefill_qk_tiles"],
            prefill_tiles_skipped=prefill["triton_prefill_qk_tiles"] - int(self.prefill_audit[:, 1].sum()),
            decode_tiles=decode_tiles,
            decode_tiles_skipped=decode_tiles - int(observed[..., 4].sum()),
        )
        return dict(tv_guided_vv=prefill, decode_visual_links=decode, attention_tiles=attention_tiles,
                    visual_positions=positions,
                    prefill_gate=drops, decode_budgets=budgets)

    def __call__(self, *, layer, phase, query, key, value, attention_mask, scaling):
        if not ((query.is_cuda or triton.knobs.runtime.interpret)
                and query.shape[0] == 1 and query.dtype in (torch.float16, torch.bfloat16)
                and key.dtype == value.dtype == query.dtype and query.shape[-1] in (64, 128)
                and query.stride(-1) == key.stride(-1) == value.stride(-1) == 1):
            raise ValueError("Triton guided attention requires batch-one CUDA FP16/BF16 QKV with head size 64 or 128")
        if not 0 <= layer < len(self.lengths):
            raise ValueError("Triton guided attention requires indexed language layers")
        heads, rows, dim = query.shape[1:]
        n = key.shape[-2]
        group = heads // key.shape[1]
        (mask, mh, mq, mk), mask_min, mask_kind = _mask_arguments(attention_mask, query, n)
        score_scale = scaling * self.score_scale
        out = torch.empty((1, rows, heads, dim), device=query.device, dtype=query.dtype)
        if phase == "prefill":
            if not (rows == n == self.prompt and self.lengths[layer] == 0
                    and (layer == 0 or self.lengths[layer - 1] == n)):
                raise ValueError("Triton guided attention requires one full, sequential prefill")
            if layer == 0:
                self._initialize(query)
                self.prefill_mask_kind = mask_kind
            elif mask_kind != self.prefill_mask_kind:
                raise ValueError("Triton guided attention requires the same mask type in every prefill layer")
            previous = self.replay_votes[layer] if self.prefill_replay is not None else self.votes[layer]
            kernel = _prefill_tuned if self.autotune else _prefill
            schedule = {} if self.autotune else {"num_warps": 8}
            kernel[(heads, triton.cdiv(n, TILE))](
                query, key, value, out, self.visual_gpu, self.kinds, previous, self.eligible, self.votes[layer + 1],
                self.links[layer], self.seen[layer], self.tile_links[layer], self.tile_seen[layer],
                mask, self.prefill_audit[layer] if self.audit else out,
                n, *query.stride()[1:3], *key.stride()[1:3],
                *value.stride()[1:3], mh, mq, mk, score_scale, self.lambdas[0], mask_min, self.score_scale,
                self.tile_vote_fraction if self.tile_gate else 0.0, self.prompt_tiles, self.tile_gate,
                heads, group, dim, self.capacity, layer == 0, mask_kind, TILE,
                self.audit, self.prefill_replay is not None, self.exp2, **schedule,
            )
        else:
            if not self.prompt < n <= self.max_length or self.lengths[layer] != n - 1:
                raise ValueError("Triton guided attention requires an append-only KV cache")
            step = n - self.prompt - 1
            random_keys, random_fallback = (out, out) if self.decode_replay is None else self._random_decode_keys(
                layer, step, mask, mask_min, mask_kind,
            )
            splits = self.kv_splits if n >= GUIDED_KV_SPLIT_MIN_TOKENS else 1
            partial, metadata = (self.partial, self.partial_metadata) if splits > 1 else (out, out)
            audit = self.decode_audit[layer, step] if self.audit else out
            text_kernel = _decode_text_tuned if self.autotune else _decode_text
            text_schedule = {} if self.autotune else {"num_warps": 4}
            text_kernel[(heads, triton.cdiv(n, TILE))](
                query, key, self.scores, self.visual_gpu, self.kinds, mask, n, self.prompt,
                query.stride(1), *key.stride()[1:3], mh, mk, score_scale, mask_min, self.score_scale,
                group, dim, self.capacity, mask_kind, TILE, **text_schedule,
            )
            attend_kernel = _decode_attend_tuned if self.autotune else _decode_attend
            attend_schedule = {} if self.autotune else {"num_warps": 8}
            attend_kernel[(heads, splits)](
                query, key, value, self.scores, out, self.visual_gpu, self.kinds,
                self.links[layer], self.seen[layer], mask, random_keys, random_fallback,
                audit, self.widths[layer, step] if self.audit else out, partial, metadata,
                self.tile_links[layer], self.tile_seen[layer], n, self.prompt, query.stride(1),
                *key.stride()[1:3], *value.stride()[1:3], mh, mk, score_scale, self.lambdas[1], mask_min, self.score_scale,
                group, dim, self.capacity, mask_kind, TILE, triton.next_power_of_2(max(TILE, n)),
                self.audit, self.decode_replay is not None, triton.cdiv(self.prompt, TILE), self.exp2, splits, self.tile_gate,
                **attend_schedule,
            )
            if splits > 1:
                _merge_decode[(heads,)](
                    partial, metadata, out, self.links[layer], self.seen[layer],
                    self.tile_links[layer], self.tile_seen[layer], audit, n,
                    dim, self.capacity, self.audit, self.exp2, splits, TILE, self.tile_gate, num_warps=4,
                )
        self.lengths[layer] = n
        return out
