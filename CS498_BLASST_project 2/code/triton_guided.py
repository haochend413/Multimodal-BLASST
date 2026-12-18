# SPDX-License-Identifier: Apache-2.0
"""CUDA inference for the combined V→V prefill and T→V decode gates."""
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
def _prefill(Q, K, V, Out, Visual, Kinds, Previous, Votes, Links, Seen, Mask, Audit,
             N, qh, qs, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN, MASK_SCALE: tl.constexpr,
             HEADS: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr,
             CAPACITY: tl.constexpr, FIRST: tl.constexpr, MASK_KIND: tl.constexpr,
             B: tl.constexpr, AUDIT: tl.constexpr, REPLAY: tl.constexpr, EXP2: tl.constexpr):
    head = tl.program_id(0)
    q_tile = tl.program_id(1)
    kv_head = head // GROUP
    lane = tl.arange(0, B)
    dims = tl.arange(0, D)
    row = q_tile * B + lane
    q = tl.load(Q + head * qh + row[:, None] * qs + dims[None, :], row[:, None] < N, 0)
    q_visual = tl.load(Visual + row, row < N, 0)
    q_text = ~q_visual & (row < N)
    has_text = tl.load(Kinds + q_tile) != 2
    dropped = tl.full((B,), False, tl.int1)
    if not FIRST:
        dropped = q_visual & (tl.load(Previous + row, row < N, 0) == 0)
    has_kept_row = tl.sum(((row < N) & ~dropped).to(tl.int32), 0) > 0
    maximum = tl.full((B,), float("-inf"), tl.float32)
    denominator = tl.full((B,), 0, tl.float32)
    numerator = tl.full((B, D), 0, tl.float32)
    history = tl.full((B,), 0, tl.uint64)
    seen = tl.full((B,), False, tl.int1)
    bypassed = tl.full((), 0, tl.int32)

    # As in ModelOpt, retain Q on chip and update the softmax as each K/V tile streams past.
    for tile in range(q_tile + 1):
        kind = tl.load(Kinds + tile)
        # Our gate can reject the entire tile before K is loaded or QK is issued.
        if has_kept_row | (kind != 2):
            col = tile * B + lane
            k_visual = tl.load(Visual + col, col < N, 0)
            allowed = (row[:, None] < N) & (col[None, :] < N) & (col[None, :] <= row[:, None])
            allowed &= ~(dropped[:, None] & k_visual[None, :])
            k = tl.load(K + kv_head * kh + dims[:, None] + col[None, :] * ks, col[None, :] < N, 0)
            scores = tl.dot(q, k) * SCALE
            if MASK_KIND != 0:
                mask = tl.load(Mask + head * mh + row[:, None] * mq + col[None, :] * mk,
                               (row[:, None] < N) & (col[None, :] < N), 0)
                if MASK_KIND == 1:
                    allowed &= mask
                else:
                    allowed &= mask > MASK_MIN
                    scores += mask.to(tl.float32) * MASK_SCALE
            scores = tl.where(allowed, scores, float("-inf"))
            local_max = tl.max(scores, 1)
            updated_max = tl.maximum(maximum, local_max)
            safe_max = tl.where(updated_max == float("-inf"), 0.0, updated_max)
            if has_text & (kind != 0):
                text_to_visual = q_text[:, None] & k_visual[None, :] & (scores > float("-inf"))
                retains_key = text_to_visual & (scores - safe_max[:, None] >= LOG_LAMBDA)
                if not REPLAY:
                    key_vote = tl.max(retains_key.to(tl.int32), 0)
                    tl.atomic_or(Votes + col, 1, (col < N) & (key_vote != 0), sem="relaxed")
                history |= tl.where(tl.max(retains_key.to(tl.int32), 1) != 0,
                                    tl.full((), 1, tl.uint64) << tile, 0)
                seen |= tl.max(text_to_visual.to(tl.int32), 1) != 0
            # The reference makes the BLASST decision across all 128 physical query rows.
            keep = (local_max > float("-inf")) & (local_max - safe_max >= LOG_LAMBDA)
            if tl.max(keep.to(tl.int32), 0) != 0:
                p = _exp(scores - safe_max[:, None], EXP2)
                alpha = _exp(maximum - safe_max, EXP2)
                v = tl.load(V + kv_head * vh + col[:, None] * vs + dims[None, :], col[:, None] < N, 0)
                numerator = tl.dot(p.to(v.dtype), v, numerator * alpha[:, None])
                denominator = denominator * alpha + tl.sum(p, 1)
            maximum = updated_max
        elif AUDIT:
            bypassed += 1
    result = numerator / tl.where(denominator > 0, denominator, 1.0)[:, None]
    tl.store(Out + (row[:, None] * HEADS + head) * D + dims[None, :], result, row[:, None] < N)
    tl.store(Links + head * CAPACITY + row, history, row < N)
    tl.store(Seen + head * CAPACITY + row, seen, row < N)
    if AUDIT:
        tl.store(Audit + head * tl.num_programs(1) + q_tile, bypassed)


@triton.jit
def _row_order(Visual, Previous, Order, N, SCAN: tl.constexpr):
    """List active rows, then gated visual rows, each in prompt order."""
    row = tl.arange(0, SCAN)
    valid = row < N
    gated = tl.load(Visual + row, valid, 0) & (tl.load(Previous + row, valid, 0) == 0)
    active = (valid & ~gated).to(tl.int32)
    through = tl.cumsum(active, 0)
    rank = tl.where(active != 0, through - 1, tl.sum(active, 0) + row - through)
    tl.store(Order + rank, row, valid)


@triton.jit
def _regrouped_rows(Visual, Previous, slot, lane, N, B: tl.constexpr):
    """Find the prompt row for each regrouped slot, matching _row_order's output."""
    active_total = tl.full((), 0, tl.int32)
    for tile in range(tl.cdiv(N, B)):
        position = tile * B + lane
        present = position < N
        gated = tl.load(Visual + position, present, 0) & (tl.load(Previous + position, present, 0) == 0)
        active_total += tl.sum((present & ~gated).to(tl.int32), 0)
    is_active = slot < active_total
    target = tl.where(is_active, slot, slot - active_total)
    row = tl.full((B,), 0, tl.int32)
    before = tl.full((), 0, tl.int32)
    # The i-th member of a group follows every position whose running group count is at most i.
    for tile in range(tl.cdiv(N, B)):
        position = tile * B + lane
        present = position < N
        gated = tl.load(Visual + position, present, 0) & (tl.load(Previous + position, present, 0) == 0)
        active = (present & ~gated).to(tl.int32)
        after = before + tl.sum(active, 0)
        size = tl.sum(present.to(tl.int32), 0)
        first = tl.where(is_active, before, tile * B - before)
        final = tl.where(is_active, after, tile * B + size - after)
        inside = (target >= first) & (target < final)
        if tl.max(inside.to(tl.int32), 0) != 0:
            through = before + tl.cumsum(active, 0)
            count = tl.where(is_active[:, None], through[None, :], (position + 1 - through)[None, :])
            row += tl.sum((present[None, :] & (count <= target[:, None])).to(tl.int32), 1)
        else:
            row += tl.where(target >= final, size, 0)
        before = after
    return row


@triton.jit
def _prefill_step(scores, V, vs, col, col_valid, dims, maximum, numerator, denominator,
                  LOG_LAMBDA, EXP2: tl.constexpr, PREFETCH: tl.constexpr):
    """Apply the BLASST test to one scored tile and fold kept values into the softmax."""
    local_max = tl.max(scores, 1)
    updated_max = tl.maximum(maximum, local_max)
    safe_max = tl.where(updated_max == float("-inf"), 0.0, updated_max)
    keep = (local_max > float("-inf")) & (local_max - safe_max >= LOG_LAMBDA)
    keep_tile = tl.max(keep.to(tl.int32), 0) != 0
    if PREFETCH:
        # Triton cannot pipeline a loop that branches around a matmul. Zeroing a
        # skipped tile's weights gives the same result and lets K and V prefetch.
        # A skipped tile never raises the running max, so alpha is one for it.
        p = tl.where(keep_tile, _exp(scores - safe_max[:, None], EXP2), 0.0)
        alpha = _exp(maximum - safe_max, EXP2)
        v = tl.load(V + col[:, None] * vs + dims[None, :], col_valid[:, None], 0)
        numerator = tl.dot(p.to(v.dtype), v, numerator * alpha[:, None])
        denominator = denominator * alpha + tl.sum(p, 1)
    elif keep_tile:
        p = _exp(scores - safe_max[:, None], EXP2)
        alpha = _exp(maximum - safe_max, EXP2)
        v = tl.load(V + col[:, None] * vs + dims[None, :], col_valid[:, None], 0)
        numerator = tl.dot(p.to(v.dtype), v, numerator * alpha[:, None])
        denominator = denominator * alpha + tl.sum(p, 1)
    return updated_max, safe_max, numerator, denominator


@triton.jit
def _prefill_compact(Q, K, V, Out, Visual, Kinds, Order, TextKeys, Previous, Votes, Links, Seen, Mask, Audit,
                     N, TEXT, qh, qs, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN,
                     MASK_SCALE: tl.constexpr, HEADS: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr,
                     CAPACITY: tl.constexpr, MASK_KIND: tl.constexpr, B: tl.constexpr, AUDIT: tl.constexpr,
                     REPLAY: tl.constexpr, EXP2: tl.constexpr, INLINE_ORDER: tl.constexpr,
                     PREFETCH: tl.constexpr):
    """Run prefill on query tiles regrouped by the gate. All masks use original positions."""
    head = tl.program_id(0)
    q_tile = tl.program_id(1)
    K += (head // GROUP) * kh
    V += (head // GROUP) * vh
    Mask += head * mh
    lane = tl.arange(0, B)
    dims = tl.arange(0, D)
    valid = q_tile * B + lane < N
    if INLINE_ORDER:
        row = tl.where(valid, _regrouped_rows(Visual, Previous, q_tile * B + lane, lane, N, B), 0)
    else:
        row = tl.load(Order + q_tile * B + lane, valid, 0)
    q = tl.load(Q + head * qh + row[:, None] * qs + dims[None, :], valid[:, None], 0)
    q_visual = tl.load(Visual + row, valid, 0)
    q_text = valid & ~q_visual
    has_text = tl.max(q_text.to(tl.int32), 0) != 0
    dropped = q_visual & (tl.load(Previous + row, valid, 0) == 0)
    last = tl.max(tl.where(valid, row, 0), 0)
    last_active = tl.max(tl.where(valid & ~dropped, row, -1), 0)
    maximum = tl.full((B,), float("-inf"), tl.float32)
    denominator = tl.full((B,), 0, tl.float32)
    numerator = tl.full((B, D), 0, tl.float32)
    history = tl.full((B,), 0, tl.uint64)
    seen = tl.full((B,), False, tl.int1)
    computed = tl.full((), 0, tl.int32)

    if last_active >= 0:
        # Key tiles keep their prompt order, so votes and packed links are unchanged.
        for tile in range(last // B + 1):
            kind = tl.load(Kinds + tile)
            col = tile * B + lane
            k_visual = tl.load(Visual + col, col < N, 0)
            allowed = valid[:, None] & (col[None, :] < N) & (col[None, :] <= row[:, None])
            allowed &= ~(dropped[:, None] & k_visual[None, :])
            k = tl.load(K + dims[:, None] + col[None, :] * ks, col[None, :] < N, 0)
            scores = tl.dot(q, k) * SCALE
            if MASK_KIND != 0:
                mask = tl.load(Mask + row[:, None] * mq + col[None, :] * mk,
                               valid[:, None] & (col[None, :] < N), 0)
                if MASK_KIND == 1:
                    allowed &= mask
                else:
                    allowed &= mask > MASK_MIN
                    scores += mask.to(tl.float32) * MASK_SCALE
            scores = tl.where(allowed, scores, float("-inf"))
            maximum, safe_max, numerator, denominator = _prefill_step(
                scores, V, vs, col, col < N, dims, maximum, numerator, denominator, LOG_LAMBDA, EXP2,
                PREFETCH)
            if has_text & (kind != 0):
                text_to_visual = q_text[:, None] & k_visual[None, :] & (scores > float("-inf"))
                retains_key = text_to_visual & (scores - safe_max[:, None] >= LOG_LAMBDA)
                if not REPLAY:
                    # Every writer stores the same value, so no atomic is needed.
                    key_vote = tl.max(retains_key.to(tl.int32), 0)
                    tl.store(Votes + col, 1, (col < N) & (key_vote != 0))
                history |= tl.where(tl.max(retains_key.to(tl.int32), 1) != 0,
                                    tl.full((), 1, tl.uint64) << tile, 0)
                seen |= tl.max(text_to_visual.to(tl.int32), 1) != 0
            if AUDIT:
                computed += 1
    else:
        # Every row is gated, so only the packed list of text keys is needed.
        text_tiles = tl.full((), 0, tl.int32)
        for tile in range(tl.cdiv(TEXT, B)):
            text_tiles += (tl.load(TextKeys + tile * B) <= last).to(tl.int32)
        for tile in range(text_tiles):
            present = tile * B + lane < TEXT
            col = tl.load(TextKeys + tile * B + lane, present, 0)
            allowed = valid[:, None] & present[None, :] & (col[None, :] <= row[:, None])
            k = tl.load(K + dims[:, None] + col[None, :] * ks, present[None, :], 0)
            scores = tl.dot(q, k) * SCALE
            if MASK_KIND != 0:
                mask = tl.load(Mask + row[:, None] * mq + col[None, :] * mk,
                               valid[:, None] & present[None, :], 0)
                if MASK_KIND == 1:
                    allowed &= mask
                else:
                    allowed &= mask > MASK_MIN
                    scores += mask.to(tl.float32) * MASK_SCALE
            scores = tl.where(allowed, scores, float("-inf"))
            maximum, safe_max, numerator, denominator = _prefill_step(
                scores, V, vs, col, present, dims, maximum, numerator, denominator, LOG_LAMBDA, EXP2,
                PREFETCH)
            if AUDIT:
                computed += 1
    result = numerator / tl.where(denominator > 0, denominator, 1.0)[:, None]
    tl.store(Out + (row[:, None] * HEADS + head) * D + dims[None, :], result, valid[:, None])
    tl.store(Links + head * CAPACITY + row, history, valid)
    tl.store(Seen + head * CAPACITY + row, seen, valid)
    if AUDIT:
        tl.store(Audit + head * tl.num_programs(1) + q_tile, computed)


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
def _decode_attend(Q, K, V, Scores, Out, Visual, Kinds, Links, Seen, Mask, RandomKeys, RandomFallback,
                   Audit, Widths, Partial, PartialMetadata,
                   N, PROMPT, qh, kh, ks, vh, vs, mh, mk, SCALE, LOG_LAMBDA, MASK_MIN, MASK_SCALE: tl.constexpr,
                   GROUP: tl.constexpr, D: tl.constexpr, CAPACITY: tl.constexpr,
                   MASK_KIND: tl.constexpr, B: tl.constexpr, SCAN: tl.constexpr,
                   AUDIT: tl.constexpr, REPLAY: tl.constexpr, PROMPT_TILES: tl.constexpr,
                   EXP2: tl.constexpr, SPLITS: tl.constexpr):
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
        seen = tl.load(Seen + head * CAPACITY + positions, use_history, 0)
        links = tl.load(Links + head * CAPACITY + positions, use_history & seen, 0).to(tl.uint64)
        wanted = tl.reduce(links, 0, _or)
        fallback = tl.max(seen.to(tl.int32), 0) == 0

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
    if SPLITS == 1:
        tl.store(Out + head * D + dims, numerator / tl.where(denominator > 0, denominator, 1.0))
        tl.store(Links + head * CAPACITY + N - 1, current_links)
        tl.store(Seen + head * CAPACITY + N - 1, current_seen)
        if AUDIT:
            tl.store(Audit + head * 4, computed_bits)
            tl.store(Audit + head * 4 + 1, fallback)
            tl.store(Audit + head * 4 + 2, computed_keys)
            tl.store(Audit + head * 4 + 3, computed_tiles)
    else:
        part = head * SPLITS + split
        tl.store(Partial + part * (D + 2) + dims, numerator)
        tl.store(Partial + part * (D + 2) + D, maximum)
        tl.store(Partial + part * (D + 2) + D + 1, denominator)
        tl.store(PartialMetadata + part * 6, current_links)
        tl.store(PartialMetadata + part * 6 + 1, current_seen)
        if AUDIT:
            tl.store(PartialMetadata + part * 6 + 2, computed_bits)
            tl.store(PartialMetadata + part * 6 + 3, fallback)
            tl.store(PartialMetadata + part * 6 + 4, computed_keys)
            tl.store(PartialMetadata + part * 6 + 5, computed_tiles)


@triton.jit
def _merge_decode(Partial, Metadata, Out, Links, Seen, Audit, N,
                  D: tl.constexpr, CAPACITY: tl.constexpr, AUDIT: tl.constexpr,
                  EXP2: tl.constexpr, SPLITS: tl.constexpr):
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
    tl.store(Links + head * CAPACITY + N - 1, tl.reduce(tl.load(Metadata + part * 6).to(tl.uint64), 0, _or))
    tl.store(Seen + head * CAPACITY + N - 1, tl.max(tl.load(Metadata + part * 6 + 1).to(tl.int32), 0) != 0)
    if AUDIT:
        tl.store(Audit + head * 4, tl.reduce(tl.load(Metadata + part * 6 + 2).to(tl.uint64), 0, _or))
        tl.store(Audit + head * 4 + 1, tl.load(Metadata + head * SPLITS * 6 + 3))
        tl.store(Audit + head * 4 + 2, tl.sum(tl.load(Metadata + part * 6 + 4), 0))
        tl.store(Audit + head * 4 + 3, tl.sum(tl.load(Metadata + part * 6 + 5), 0))


@triton.jit
def _fold(score, V, col, vs, dims, maximum, numerator, denominator, EXP2: tl.constexpr):
    """Add one key tile to the online softmax, loading V only if a key survived."""
    kept_max = tl.max(score, 0)
    if kept_max > float("-inf"):
        updated_max = tl.maximum(maximum, kept_max)
        alpha = _exp(maximum - updated_max, EXP2)
        p = _exp(score - updated_max, EXP2)
        v = tl.load(V + col[:, None] * vs + dims[None, :], (score > float("-inf"))[:, None], 0).to(tl.float32)
        numerator = numerator * alpha + tl.sum(p[:, None] * v, 0)
        denominator = denominator * alpha + tl.sum(p, 0)
        maximum = updated_max
    return maximum, numerator, denominator


@triton.jit
def _decode_mega(Q, K, V, Out, Visual, Kinds, Links, Seen, Mask, RandomKeys, RandomFallback, Audit, Widths,
                 N, PROMPT, qh, kh, ks, vh, vs, mh, mk, SCALE, LOG_LAMBDA, MASK_MIN, MASK_SCALE: tl.constexpr,
                 GROUP: tl.constexpr, D: tl.constexpr, CAPACITY: tl.constexpr, MASK_KIND: tl.constexpr,
                 B: tl.constexpr, AUDIT: tl.constexpr, REPLAY: tl.constexpr, PROMPT_TILES: tl.constexpr,
                 EXP2: tl.constexpr):
    """Run text scoring, link lookup, and visual attention for one head in one program."""
    head = tl.program_id(0)
    K += (head // GROUP) * kh
    V += (head // GROUP) * vh
    lane = tl.arange(0, B)
    dims = tl.arange(0, D)
    slots = tl.arange(0, CAPACITY // B)
    q = tl.load(Q + head * qh + dims).to(tl.float32)
    maximum = tl.full((), float("-inf"), tl.float32)
    denominator = tl.full((), 0, tl.float32)
    numerator = tl.full((D,), 0, tl.float32)
    text_max = tl.full((), float("-inf"), tl.float32)
    text_tile_max = tl.full((CAPACITY // B,), float("-inf"), tl.float32)
    wanted = tl.full((), 0, tl.uint64)
    has_history = tl.full((), False, tl.int1)

    # A text tile's cutoff depends only on tiles to its left, so its decision is
    # final here and its keys and links can be consumed without storing scores.
    for tile in range(tl.cdiv(N, B)):
        pure_vision = tl.load(Kinds + tile, tile * B < PROMPT, 0) == 2
        if not pure_vision or (tile + 1) * B > PROMPT:
            col = tile * B + lane
            allowed = (col < N) & ~tl.load(Visual + col, col < PROMPT, 0)
            if MASK_KIND != 0:
                mask = tl.load(Mask + head * mh + col * mk, col < N, 0)
                if MASK_KIND == 1:
                    allowed &= mask
                else:
                    allowed &= mask > MASK_MIN
            k = tl.load(K + col[:, None] * ks + dims[None, :], allowed[:, None], 0).to(tl.float32)
            score = tl.sum(k * q[None, :], 1) * SCALE
            if MASK_KIND == 2:
                score += mask.to(tl.float32) * MASK_SCALE
            score = tl.where(allowed, score, float("-inf"))
            local_max = tl.max(score, 0)
            text_max = tl.maximum(text_max, local_max)
            text_tile_max = tl.where(slots == tile, local_max, text_tile_max)
            if (local_max > float("-inf")) & (local_max - text_max >= LOG_LAMBDA):
                if not REPLAY:
                    use_history = (col < N - 1) & (score > float("-inf"))
                    seen = tl.load(Seen + head * CAPACITY + col, use_history, 0)
                    links = tl.load(Links + head * CAPACITY + col, use_history & seen, 0).to(tl.uint64)
                    wanted |= tl.reduce(links, 0, _or)
                    has_history |= tl.max(seen.to(tl.int32), 0) != 0
                maximum, numerator, denominator = _fold(
                    score, V, col, vs, dims, maximum, numerator, denominator, EXP2)

    if REPLAY:
        fallback = tl.load(RandomFallback + head)
    else:
        fallback = ~has_history
    joint_max = tl.full((), float("-inf"), tl.float32)
    current_links = tl.full((), 0, tl.uint64)
    current_seen = tl.full((), False, tl.int1)
    computed_bits = tl.full((), 0, tl.uint64)
    computed_keys = tl.full((), 0, tl.int32)
    computed_tiles = tl.full((), 0, tl.int32)
    # Visual keys exist only in the prompt, and the fallback cutoff looks left.
    for tile in range(PROMPT_TILES):
        local_max = tl.max(tl.where(slots == tile, text_tile_max, float("-inf")), 0)
        joint_max = tl.maximum(joint_max, local_max)
        if tl.load(Kinds + tile) != 0:
            col = tile * B + lane
            bit = tl.full((), 1, tl.uint64) << tile
            compute = tl.load(Visual + col, col < PROMPT, 0)
            if MASK_KIND != 0:
                mask = tl.load(Mask + head * mh + col * mk, col < N, 0)
                if MASK_KIND == 1:
                    compute &= mask
                else:
                    compute &= mask > MASK_MIN
            has_visual = tl.max(compute.to(tl.int32), 0) != 0
            current_seen |= has_visual
            if AUDIT:
                tl.store(Widths + head * PROMPT_TILES + tile, tl.sum(compute.to(tl.int32), 0))
            if REPLAY:
                compute &= tl.load(RandomKeys + head * PROMPT + col, col < PROMPT, 0)
                execute = tl.max(compute.to(tl.int32), 0) != 0
            else:
                execute = has_visual & (fallback | ((wanted & bit) != 0))
            if execute:
                k = tl.load(K + col[:, None] * ks + dims[None, :], compute[:, None], 0).to(tl.float32)
                score = tl.sum(k * q[None, :], 1) * SCALE
                if MASK_KIND == 2:
                    score += mask.to(tl.float32) * MASK_SCALE
                score = tl.where(compute, score, float("-inf"))
                if AUDIT:
                    computed_bits |= bit
                    computed_keys += tl.sum(compute.to(tl.int32), 0)
                    computed_tiles += 1
                local_max = tl.maximum(local_max, tl.max(score, 0))
                joint_max = tl.maximum(joint_max, local_max)
                # Linked tiles are always kept. Fallback heads use the joint BLASST cutoff.
                if ~fallback | (local_max - joint_max >= LOG_LAMBDA):
                    current_links |= tl.where(tl.max(score, 0) > float("-inf"), bit, 0)
                    maximum, numerator, denominator = _fold(
                        score, V, col, vs, dims, maximum, numerator, denominator, EXP2)
    tl.store(Out + head * D + dims, numerator / tl.where(denominator > 0, denominator, 1.0))
    tl.store(Links + head * CAPACITY + N - 1, current_links)
    tl.store(Seen + head * CAPACITY + N - 1, current_seen)
    if AUDIT:
        tl.store(Audit + head * 4, computed_bits)
        tl.store(Audit + head * 4 + 1, fallback)
        tl.store(Audit + head * 4 + 2, computed_keys)
        tl.store(Audit + head * 4 + 3, computed_tiles)


_PIPELINE_CONFIGS = [triton.Config({}, num_warps=warps, num_stages=stages)
                     for warps in (4, 8) for stages in (1, 2, 3)]
_prefill_tuned = triton.autotune(
    _PIPELINE_CONFIGS, key=["CAPACITY", "D", "GROUP", "FIRST", "MASK_KIND", "AUDIT", "REPLAY", "EXP2"],
    reset_to_zero=["Votes"],
)(_prefill)
_prefill_compact_tuned = triton.autotune(
    _PIPELINE_CONFIGS, key=["CAPACITY", "D", "GROUP", "MASK_KIND", "AUDIT", "REPLAY", "EXP2", "INLINE_ORDER", "PREFETCH"],
    reset_to_zero=["Votes"],
)(_prefill_compact)
_decode_text_tuned = triton.autotune(
    [triton.Config({}, num_warps=warps) for warps in (2, 4, 8)],
    key=["CAPACITY", "D", "GROUP", "MASK_KIND", "MASK_SCALE"],
)(_decode_text)
_decode_attend_tuned = triton.autotune(
    _PIPELINE_CONFIGS, key=["SCAN", "D", "GROUP", "MASK_KIND", "AUDIT", "REPLAY", "EXP2", "SPLITS"],
)(_decode_attend)
_decode_mega_tuned = triton.autotune(
    _PIPELINE_CONFIGS, key=["CAPACITY", "D", "GROUP", "MASK_KIND", "AUDIT", "REPLAY", "EXP2"],
)(_decode_mega)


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


class TritonGuidedAttention:
    """One prompt's packed link history and layer-to-layer visual row votes."""

    def __init__(self, visual, layers, decode_tokens, prefill_lambda, decode_lambda,
                 *, audit=False, prefill_replay=None, decode_replay=None,
                 autotune=False, exp2=False, kv_splits=1, megakernel=False,
                 compact_prefill=False, compact_megakernel=False, prefetch=False):
        self.visual = visual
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
        if megakernel and kv_splits > 1:
            raise ValueError("the decode megakernel is one launch per layer and cannot use KV splits")
        self.kv_splits = kv_splits
        self.megakernel = megakernel
        self.compact_prefill = compact_prefill or compact_megakernel
        self.compact_megakernel = compact_megakernel
        if prefetch and not self.compact_prefill:
            raise ValueError("prefill prefetching requires compact prefill")
        self.prefetch = prefetch
        self.audit = audit
        self.prefill_replay = prefill_replay
        self.decode_replay = decode_replay

    def _initialize(self, query):
        device = query.device
        self.visual_gpu = self.visual.to(device)
        padded = torch.nn.functional.pad(self.visual, (0, -self.prompt % TILE)).reshape(-1, TILE)
        counts = padded.sum(1)
        sizes = (self.prompt - torch.arange(len(counts)) * TILE).clamp(max=TILE)
        self.kinds = ((counts > 0).int() + (counts == sizes).int()).to(device)
        if self.compact_prefill:
            text_keys = (~self.visual).nonzero().flatten().int()
            self.text_count = len(text_keys)
            self.text_keys = text_keys.to(device)
            if not self.compact_megakernel:
                self.row_order = torch.empty(self.prompt, device=device, dtype=torch.int32)
        heads = query.shape[1]
        self.votes = torch.zeros((len(self.lengths) + 1, self.prompt), device=device, dtype=torch.int32).unbind(0)
        if self.prefill_replay is not None:
            keep = torch.ones((len(self.lengths), self.prompt), dtype=torch.int32)
            for layer, dropped in self.prefill_replay.items():
                keep[layer, dropped] = 0
            self.replay_votes = keep.to(device).unbind(0)
        shape = (len(self.lengths), heads, self.capacity)
        self.links = torch.empty(shape, device=device, dtype=torch.int64).unbind(0)
        self.seen = torch.empty(shape, device=device, dtype=torch.bool).unbind(0)
        if not self.megakernel:
            self.scores = torch.empty((heads, self.capacity), device=device, dtype=torch.float32)
        if self.kv_splits > 1 and self.max_length >= GUIDED_KV_SPLIT_MIN_TOKENS:
            self.partial = torch.empty((heads, self.kv_splits, query.shape[-1] + 2), device=device,
                                       dtype=torch.float32)
            self.partial_metadata = torch.empty((heads, self.kv_splits, 6), device=device, dtype=torch.int64)
        if self.audit:
            layers = len(self.lengths)
            steps = self.max_length - self.prompt
            tiles = triton.cdiv(self.prompt, TILE)
            self.prefill_audit = torch.empty((layers, heads, tiles), dtype=torch.int32, device=device)
            self.decode_audit = torch.empty((layers, steps, heads, 4), dtype=torch.int64, device=device)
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

    def audit_result(self):
        """Return skip counters and the exact guided budgets for the random arm."""
        drops = self.prefill_replay
        positions = self.visual_positions.tolist()
        if drops is None:
            voted = torch.stack(self.votes[1:-1]).cpu() if len(self.lengths) > 1 else []
            drops = {0: []}
            drops.update({layer: (self.visual & ~row.bool()).nonzero().flatten().tolist()
                          for layer, row in enumerate(voted, start=1)})
        ranks = {position: rank for rank, position in enumerate(positions, start=1)}
        _, heads, tiles = self.prefill_audit.shape
        causal_tiles = tiles * (tiles + 1) // 2 * len(self.lengths) * heads
        tiles_bypassed = int(self.prefill_audit.sum())
        if self.compact_prefill:
            # Layer zero counts bypassed tiles. Regrouped layers count computed ones.
            first = int(self.prefill_audit[0].sum())
            tiles_bypassed = first + causal_tiles // len(self.lengths) * (len(self.lengths) - 1) - (tiles_bypassed - first)
        vv_pairs = len(positions) * (len(positions) + 1) // 2
        prefill = dict(
            visual_query_tokens=len(positions) * len(self.lengths),
            visual_query_tokens_gateable=len(positions) * (len(self.lengths) - 1),
            visual_query_tokens_selected=len(positions) * len(self.lengths) - sum(map(len, drops.values())),
            vv_pairs=vv_pairs * len(self.lengths),
            vv_pairs_bypassed=sum(ranks[position] for rows in drops.values() for position in rows),
            triton_prefill_qk_tiles=causal_tiles,
            triton_prefill_qk_tiles_bypassed=tiles_bypassed,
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
        return dict(tv_guided_vv=prefill, decode_visual_links=decode, visual_positions=positions,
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
            previous = self.replay_votes[layer] if self.prefill_replay is not None else self.votes[layer]
            if self.compact_prefill and layer:
                row_order = out
                if not self.compact_megakernel:
                    row_order = self.row_order
                    _row_order[(1,)](self.visual_gpu, previous, row_order, n,
                                     triton.next_power_of_2(max(TILE, n)), num_warps=8)
                kernel = _prefill_compact_tuned if self.autotune else _prefill_compact
                schedule = {} if self.autotune else {"num_warps": 8, "num_stages": 2}
                kernel[(heads, triton.cdiv(n, TILE))](
                    query, key, value, out, self.visual_gpu, self.kinds, row_order, self.text_keys,
                    previous, self.votes[layer + 1], self.links[layer], self.seen[layer], mask,
                    self.prefill_audit[layer] if self.audit else out, n, self.text_count,
                    *query.stride()[1:3], *key.stride()[1:3], *value.stride()[1:3], mh, mq, mk,
                    score_scale, self.lambdas[0], mask_min, self.score_scale, heads, group, dim, self.capacity,
                    mask_kind, TILE, self.audit, self.prefill_replay is not None, self.exp2,
                    self.compact_megakernel, self.prefetch, **schedule,
                )
                self.lengths[layer] = n
                return out
            kernel = _prefill_tuned if self.autotune else _prefill
            schedule = {} if self.autotune else {"num_warps": 8}
            kernel[(heads, triton.cdiv(n, TILE))](
                query, key, value, out, self.visual_gpu, self.kinds, previous, self.votes[layer + 1],
                self.links[layer], self.seen[layer], mask, self.prefill_audit[layer] if self.audit else out,
                n, *query.stride()[1:3], *key.stride()[1:3],
                *value.stride()[1:3], mh, mq, mk, score_scale, self.lambdas[0], mask_min, self.score_scale,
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
            if self.megakernel:
                kernel = _decode_mega_tuned if self.autotune else _decode_mega
                schedule = {} if self.autotune else {"num_warps": 8}
                kernel[(heads,)](
                    query, key, value, out, self.visual_gpu, self.kinds, self.links[layer], self.seen[layer],
                    mask, random_keys, random_fallback, self.decode_audit[layer, step] if self.audit else out,
                    self.widths[layer, step] if self.audit else out,
                    n, self.prompt, query.stride(1), *key.stride()[1:3], *value.stride()[1:3], mh, mk,
                    score_scale, self.lambdas[1], mask_min, self.score_scale,
                    group, dim, self.capacity, mask_kind, TILE, self.audit, self.decode_replay is not None,
                    triton.cdiv(self.prompt, TILE), self.exp2, **schedule,
                )
                self.lengths[layer] = n
                return out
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
                n, self.prompt, query.stride(1),
                *key.stride()[1:3], *value.stride()[1:3], mh, mk, score_scale, self.lambdas[1], mask_min, self.score_scale,
                group, dim, self.capacity, mask_kind, TILE, triton.next_power_of_2(max(TILE, n)),
                self.audit, self.decode_replay is not None, triton.cdiv(self.prompt, TILE), self.exp2, splits,
                **attend_schedule,
            )
            if splits > 1:
                _merge_decode[(heads,)](
                    partial, metadata, out, self.links[layer], self.seen[layer], audit, n,
                    dim, self.capacity, self.audit, self.exp2, splits, num_warps=4,
                )
        self.lengths[layer] = n
        return out
