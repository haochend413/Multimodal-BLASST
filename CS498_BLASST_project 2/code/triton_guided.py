# SPDX-License-Identifier: Apache-2.0
"""CUDA inference for the combined V→V prefill and T→V decode gates."""
import math

import torch
import triton
import triton.language as tl


TILE = 128
MAX_TILES = 64


@triton.jit
def _or(a, b):
    return a | b


@triton.jit
def _max(a, b):
    return tl.maximum(a, b)


@triton.jit
def _prefill(Q, K, V, Out, Visual, Kinds, Previous, Votes, Links, Seen, Mask,
             N, qh, qs, kh, ks, vh, vs, mh, mq, mk, SCALE, LOG_LAMBDA, MASK_MIN,
             HEADS: tl.constexpr, GROUP: tl.constexpr, D: tl.constexpr,
             CAPACITY: tl.constexpr, FIRST: tl.constexpr, MASK_KIND: tl.constexpr,
             B: tl.constexpr):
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
                    scores += mask.to(tl.float32)
            scores = tl.where(allowed, scores, float("-inf"))
            local_max = tl.max(scores, 1)
            updated_max = tl.maximum(maximum, local_max)
            safe_max = tl.where(updated_max == float("-inf"), 0.0, updated_max)
            if has_text & (kind != 0):
                text_to_visual = q_text[:, None] & k_visual[None, :] & (scores > float("-inf"))
                retains_key = text_to_visual & (scores - safe_max[:, None] >= LOG_LAMBDA)
                key_vote = tl.max(retains_key.to(tl.int32), 0)
                tl.atomic_or(Votes + col, 1, (col < N) & (key_vote != 0), sem="relaxed")
                history |= tl.where(tl.max(retains_key.to(tl.int32), 1) != 0,
                                    tl.full((), 1, tl.uint64) << tile, 0)
                seen |= tl.max(text_to_visual.to(tl.int32), 1) != 0
            # The reference makes the BLASST decision across all 128 physical query rows.
            keep = (local_max > float("-inf")) & (local_max - safe_max >= LOG_LAMBDA)
            if tl.max(keep.to(tl.int32), 0) != 0:
                p = tl.exp(scores - safe_max[:, None])
                alpha = tl.exp(maximum - safe_max)
                v = tl.load(V + kv_head * vh + col[:, None] * vs + dims[None, :], col[:, None] < N, 0)
                numerator = tl.dot(p.to(v.dtype), v, numerator * alpha[:, None])
                denominator = denominator * alpha + tl.sum(p, 1)
            maximum = updated_max
    result = numerator / tl.where(denominator > 0, denominator, 1.0)[:, None]
    tl.store(Out + (row[:, None] * HEADS + head) * D + dims[None, :], result, row[:, None] < N)
    tl.store(Links + head * CAPACITY + row, history, row < N)
    tl.store(Seen + head * CAPACITY + row, seen, row < N)


@triton.jit
def _decode_text(Q, K, Scores, Visual, Kinds, Mask, N, PROMPT, qh, kh, ks, mh, mk,
                 SCALE, MASK_MIN, GROUP: tl.constexpr, D: tl.constexpr, CAPACITY: tl.constexpr,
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
            score += mask.to(tl.float32)
        score = tl.where(allowed, score, float("-inf"))
    tl.store(Scores + head * CAPACITY + col, score, col < N)


@triton.jit
def _decode_attend(Q, K, V, Scores, Out, Visual, Kinds, Links, Seen, Mask,
                   N, PROMPT, qh, kh, ks, vh, vs, mh, mk, SCALE, LOG_LAMBDA, MASK_MIN,
                   GROUP: tl.constexpr, D: tl.constexpr, CAPACITY: tl.constexpr,
                   MASK_KIND: tl.constexpr, B: tl.constexpr, SCAN: tl.constexpr):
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
    for tile in range(tl.cdiv(N, B)):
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
            current_seen |= tl.max(visual_allowed.to(tl.int32), 0) != 0
            if fallback | ((wanted & bit) != 0):
                k = tl.load(K + kv_head * kh + col[:, None] * ks + dims[None, :],
                            visual_allowed[:, None], 0).to(tl.float32)
                visual_scores = tl.sum(k * q[None, :], 1) * SCALE
                if MASK_KIND == 2:
                    visual_scores += mask.to(tl.float32)
                visual_scores = tl.where(visual_allowed, visual_scores, float("-inf"))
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
            alpha = tl.exp(maximum - updated_max)
            p = tl.exp(score - updated_max)
            v = tl.load(V + kv_head * vh + col[:, None] * vs + dims[None, :],
                        (score > float("-inf"))[:, None], 0).to(tl.float32)
            numerator = numerator * alpha + tl.sum(p[:, None] * v, 0)
            denominator = denominator * alpha + tl.sum(p, 0)
            maximum = updated_max
    tl.store(Out + head * D + dims, numerator / tl.where(denominator > 0, denominator, 1.0))
    tl.store(Links + head * CAPACITY + N - 1, current_links)
    tl.store(Seen + head * CAPACITY + N - 1, current_seen)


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

    def __init__(self, visual, layers, decode_tokens, prefill_lambda, decode_lambda):
        self.visual = visual
        self.prompt = len(visual)
        self.max_length = self.prompt + decode_tokens - 1
        if self.max_length > MAX_TILES * TILE:
            raise ValueError("Triton guided attention supports up to 8,192 prompt plus decode-cache positions")
        self.capacity = triton.next_power_of_2(max(TILE, self.max_length))
        self.lengths = [0] * layers
        self.lambdas = math.log(prefill_lambda), math.log(decode_lambda)

    def _initialize(self, query):
        device = query.device
        self.visual_gpu = self.visual.to(device)
        padded = torch.nn.functional.pad(self.visual, (0, -self.prompt % TILE)).reshape(-1, TILE)
        counts = padded.sum(1)
        sizes = (self.prompt - torch.arange(len(counts)) * TILE).clamp(max=TILE)
        self.kinds = ((counts > 0).int() + (counts == sizes).int()).to(device)
        heads = query.shape[1]
        self.votes = torch.zeros((len(self.lengths) + 1, self.prompt), device=device, dtype=torch.int32).unbind(0)
        shape = (len(self.lengths), heads, self.capacity)
        self.links = torch.empty(shape, device=device, dtype=torch.int64).unbind(0)
        self.seen = torch.empty(shape, device=device, dtype=torch.bool).unbind(0)
        self.scores = torch.empty((heads, self.capacity), device=device, dtype=torch.float32)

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
        out = torch.empty((1, rows, heads, dim), device=query.device, dtype=query.dtype)
        if phase == "prefill":
            if not (rows == n == self.prompt and self.lengths[layer] == 0
                    and (layer == 0 or self.lengths[layer - 1] == n)):
                raise ValueError("Triton guided attention requires one full, sequential prefill")
            if layer == 0:
                self._initialize(query)
            _prefill[(heads, triton.cdiv(n, TILE))](
                query, key, value, out, self.visual_gpu, self.kinds, self.votes[layer], self.votes[layer + 1],
                self.links[layer], self.seen[layer], mask, n, *query.stride()[1:3], *key.stride()[1:3],
                *value.stride()[1:3], mh, mq, mk, scaling, self.lambdas[0], mask_min,
                heads, group, dim, self.capacity, layer == 0, mask_kind, TILE, num_warps=8,
            )
        else:
            if not self.prompt < n <= self.max_length or self.lengths[layer] != n - 1:
                raise ValueError("Triton guided attention requires an append-only KV cache")
            _decode_text[(heads, triton.cdiv(n, TILE))](
                query, key, self.scores, self.visual_gpu, self.kinds, mask, n, self.prompt,
                query.stride(1), *key.stride()[1:3], mh, mk, scaling, mask_min,
                group, dim, self.capacity, mask_kind, TILE, num_warps=4,
            )
            _decode_attend[(heads,)](
                query, key, value, self.scores, out, self.visual_gpu, self.kinds,
                self.links[layer], self.seen[layer], mask, n, self.prompt, query.stride(1),
                *key.stride()[1:3], *value.stride()[1:3], mh, mk, scaling, self.lambdas[1], mask_min,
                group, dim, self.capacity, mask_kind, TILE, triton.next_power_of_2(max(TILE, n)), num_warps=8,
            )
        self.lengths[layer] = n
        return out
