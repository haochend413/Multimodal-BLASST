"""Use prefill text-to-vision links to select visual keys during decode."""
from collections import Counter
from decimal import Decimal
from functools import cached_property
from random import Random

import torch

from region_max import row_tile_margins


DECODE_LINK_COUNTS = (
    "decode_head_steps", "decode_link_fallback_heads", "decode_visual_tiles",
    "decode_visual_tiles_bypassed", "decode_visual_keys", "decode_visual_keys_bypassed",
)
DECODE_HISTORY_COUNTS = ("decode_generated_history_head_steps",)


class DecodeVisualLinks:
    """Own per-prompt boolean masks indexed by layer, head, position, and visual tile."""

    def __init__(self, visual, tile_size, *, extend_history=False, budgets=None, collect_counts=True,
                 drop_percent=None, random_drop=False, drop_seed="", first_decode_layer=0, decode_capacity=0):
        self.visual = visual.bool().cpu()
        self.tile_size = tile_size
        self.extend_history = extend_history
        self.first_decode_layer = first_decode_layer
        self.budgets = budgets
        self.collect_counts = collect_counts
        self.random_drop = random_drop
        self.drop_seed = drop_seed
        self.decode_capacity = decode_capacity
        self.drop_counts = None
        if drop_percent is not None:
            numerator, denominator = Decimal(str(drop_percent)).as_integer_ratio()
            self.drop_counts = torch.tensor([
                count * numerator // (100 * denominator)
                for count in range(int(self.visual.sum()) + 1)
            ])
        self.layers = {}
        self.history_storage = {}
        self.geometry = {}
        self.position_cache = {}
        self.counts = Counter(dict.fromkeys(DECODE_LINK_COUNTS, 0))
        if extend_history:
            self.counts.update(dict.fromkeys(DECODE_HISTORY_COUNTS, 0))

    @cached_property
    def prompt_geometry(self):
        positions = self.visual.nonzero().flatten()
        tiles, columns = torch.unique(positions // self.tile_size, return_inverse=True)
        text = (~self.visual).nonzero().flatten()
        return self.visual, positions, tiles, columns, text

    @cached_property
    def all_visual_chunks(self):
        return tuple(bool(chunk.all()) for chunk in self.visual.split(self.tile_size))

    def start_layer(self, layer, heads, device):
        device = torch.device(device)
        if device not in self.geometry:
            self.geometry[device] = tuple(item.to(device) for item in self.prompt_geometry)
        visual, visual_positions, visual_tiles, visual_columns, _ = self.geometry[device]
        length = len(visual)
        capacity = length + (self.decode_capacity if self.extend_history else 0)
        links = torch.zeros(heads, capacity, len(visual_tiles), dtype=torch.bool, device=device)
        history = torch.zeros(heads, capacity, dtype=torch.bool, device=device)
        if self.extend_history:
            self.history_storage[layer] = links, history
        self.layers[layer] = links[:, :length], history[:, :length], visual_positions, visual_tiles, visual_columns

    def record(self, layer, start, tiles, ln_lambda, mask, *, tile_max=None):
        links, history, _, visual_tiles, _ = self.layers[layer]
        rows = tiles.shape[-3]
        if start % self.tile_size == 0 and rows == min(self.tile_size, len(self.visual) - start):
            if self.all_visual_chunks[start // self.tile_size]:
                return
        scores = tiles[0].flatten(-2)
        length = len(self.visual)
        visual = self.geometry[scores.device][0]
        if mask is not None and mask.dtype != torch.bool:
            unmasked = mask[0] > torch.finfo(mask.dtype).min
            scores = scores[..., :length].masked_fill(~unmasked, -torch.inf)
            tiles = torch.nn.functional.pad(scores, (0, -length % self.tile_size), value=-torch.inf)
            tiles = tiles.unflatten(-1, (-1, self.tile_size)).unsqueeze(0)
            tile_max = None
        visual_scores = scores[..., :length].masked_fill(~visual, -torch.inf)
        padded = torch.nn.functional.pad(visual_scores, (0, -length % self.tile_size), value=-torch.inf)
        visual_max = padded.unflatten(-1, (-1, self.tile_size)).amax(-1).index_select(-1, visual_tiles)
        maxima = tiles[0].amax(-1) if tile_max is None else tile_max[0]
        running = maxima.cummax(-1).values.index_select(-1, visual_tiles)
        valid = torch.isfinite(visual_max) & ~visual[start:start + scores.shape[-2], None]
        end = start + scores.shape[-2]
        links[:, start:end] = valid & (visual_max - running >= ln_lambda)
        history[:, start:end] = valid.any(-1)

    def budgeted_visual_keys(self, layer, step, allowed, columns, links, usable):
        """Choose the same number of visible keys per head in both sweep arms."""
        device = allowed.device
        seed = Random(f"{self.drop_seed}:{layer}:{step}").getrandbits(63)
        generator = torch.Generator(device=device).manual_seed(seed)
        order = torch.rand(allowed.shape, device=device, dtype=torch.float64, generator=generator).argsort(-1)

        # Rank by how many retained text positions link to each key's tile. The
        # shuffle breaks ties and supplies the order for the random control.
        priorities = torch.zeros_like(allowed, dtype=torch.int32)
        if not self.random_drop:
            votes = (links & usable.unsqueeze(-1)).sum(dim=1, dtype=torch.int32)
            priorities = votes[:, columns]
        priorities.masked_fill_(~allowed, -1)
        ranked = order.gather(1, priorities.gather(1, order).argsort(dim=1, descending=True, stable=True))
        eligible = allowed.sum(dim=1)
        keep = eligible - self.drop_counts.to(device)[eligible]
        selected = torch.arange(allowed.shape[1], device=device) < keep[:, None]
        return torch.zeros_like(allowed).scatter_(1, ranked, selected)

    def decode(self, layer, query, key, value, mask, scaling, ln_lambda, score_tiles, *, return_skip=True):
        """Return one joint attention output and the physical-tile skip mask."""
        heads, length = query.shape[1], key.shape[-2]
        device = query.device
        prompt_length = len(self.visual)
        links, history, visual_positions, visual_tiles, visual_columns = self.layers[layer]
        history_length = history.shape[1]
        if self.extend_history and history_length != length - 1:
            raise ValueError("Growing decode links require a sequential, append-only KV cache")
        cached = self.position_cache.get(device)
        if cached is None or cached[0] != length:
            text = self.geometry[device][-1]
            generated = torch.arange(prompt_length, length, device=device)
            text_positions = torch.cat((text, generated))
            position_tiles = torch.arange(length, device=device) // self.tile_size
            self.position_cache[device] = length, text_positions, position_tiles
        else:
            _, text_positions, position_tiles = cached
        q = query[0].float()
        k = key[0]
        text_scores = (q @ k.index_select(-2, text_positions).float().transpose(-1, -2)).squeeze(1) * scaling

        if mask is None:
            allowed = torch.ones(1, length, dtype=torch.bool, device=device).expand(heads, -1)
        else:
            mask = mask.expand(1, heads, 1, length)[0, :, 0]
            allowed = mask if mask.dtype == torch.bool else mask > torch.finfo(mask.dtype).min

        def apply_mask(scores, head_indices, key_indices):
            if mask is None:
                return scores
            if mask.dtype != torch.bool:
                scores = scores + mask[head_indices, key_indices].float()
            return scores.masked_fill(~allowed[head_indices, key_indices], -torch.inf)

        head_ids = torch.arange(heads, device=device)
        text_scores = apply_mask(text_scores, head_ids[:, None], text_positions)
        full = q.new_full((heads, length), -torch.inf)
        full.index_copy_(1, text_positions, text_scores)
        text_tiles = score_tiles(full, None)
        text_max = text_tiles.amax(-1)
        text_kept = torch.isfinite(text_max) & (row_tile_margins(text_max) >= ln_lambda)
        kept_keys = text_kept.index_select(1, position_tiles) & torch.isfinite(full)
        usable = kept_keys[:, :history_length] & history
        visual_allowed = allowed[:, visual_positions]
        if self.drop_counts is None:
            fallback = ~usable.any(-1)
            selected = (links & usable.unsqueeze(-1)).any(dim=1)
            if self.budgets is not None and self.budgets.sample_keys:
                compute, fallback = self.budgets.select_keys(layer, visual_allowed, visual_columns, selected, fallback)
            else:
                if self.budgets is not None:
                    selected, fallback = self.budgets.select(layer, visual_allowed, visual_columns, selected, fallback)
                compute = visual_allowed & (selected[:, visual_columns] | fallback[:, None])
        else:
            # Falling back to all visual keys would exceed the sweep's budget.
            fallback = torch.zeros(heads, dtype=torch.bool, device=device)
            compute = self.budgeted_visual_keys(
                layer, length - prompt_length, visual_allowed, visual_columns, links, usable,
            )
        visual_heads, visual_keys = compute.nonzero(as_tuple=True)
        columns = visual_positions[visual_keys]
        visual_scores = (q[visual_heads] * k[visual_heads, columns].float().unsqueeze(1)).sum(-1).squeeze(1) * scaling
        full[visual_heads, columns] = apply_mask(visual_scores, visual_heads, columns)

        full_tiles = score_tiles(full, None)
        ordinary_keep = row_tile_margins(full_tiles.amax(-1)) >= ln_lambda
        if self.drop_counts is None:
            visual_kept = compute & (~fallback[:, None] | ordinary_keep[:, visual_tiles[visual_columns]])
            kept_keys[:, visual_positions] = visual_kept
        else:
            # Apply ordinary BLASST to the joint scores after budgeting visual QK.
            kept_keys = ordinary_keep.index_select(1, position_tiles) & torch.isfinite(full)
            visual_kept = kept_keys[:, visual_positions]
        scores = full.masked_fill(~kept_keys, -torch.inf)
        # Masked rows contribute zero, as in SDPA.
        probs = torch.softmax(scores, dim=-1).nan_to_num().unsqueeze(1)
        output = probs.to(value.dtype) @ value[0]

        skip = ~torch.isfinite(score_tiles(scores, None).amax(-1)) if return_skip else None
        flags = [visual_allowed, compute] if self.collect_counts else []
        if self.extend_history:
            flags.append(visual_kept & torch.isfinite(full[:, visual_positions]))
        if flags:
            source = torch.stack(flags).int()
            tile_flags = torch.zeros((len(flags), heads, len(visual_tiles)), dtype=torch.int32, device=device)
            tile_flags.scatter_reduce_(2, visual_columns.expand_as(source), source, reduce="amax")
        if self.collect_counts:
            eligible_tiles, computed_tiles = tile_flags[:2].sum(dim=(1, 2)).tolist()
            eligible_keys = int(visual_allowed.sum())
            self.counts.update(dict(zip(DECODE_LINK_COUNTS, (
                heads, int(fallback.sum()), eligible_tiles, eligible_tiles - computed_tiles,
                eligible_keys, eligible_keys - len(columns),
            ))))
        if self.extend_history:
            # Save the final visual decisions at this query's KV-cache position.
            link_store, history_store = self.history_storage[layer]
            if length > history_store.shape[1]:
                extra = max(16, history_store.shape[1] - prompt_length)
                link_store = torch.nn.functional.pad(links, (0, 0, 0, extra))
                history_store = torch.nn.functional.pad(history, (0, extra))
                self.history_storage[layer] = link_store, history_store
            link_store[:, history_length] = tile_flags[-1]
            history_store[:, history_length] = visual_allowed.any(-1)
            self.layers[layer] = (
                link_store[:, :length], history_store[:, :length],
                visual_positions, visual_tiles, visual_columns,
            )
            if self.collect_counts:
                self.counts["decode_generated_history_head_steps"] += int(usable[:, prompt_length:].any(-1).sum())
        return output.unsqueeze(0), skip
