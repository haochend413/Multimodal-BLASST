"""Match post-BLASST tile drops on a shared first-stage skip mask."""

from collections import Counter
from decimal import Decimal
from random import Random

import torch


class PostBLASSTTiles:
    def __init__(self, visual, tile_size, arm, drop_percent, seed, reference=None):
        self.pure = {index for index, rows in enumerate(visual.split(tile_size))
                     if len(rows) == tile_size and rows.all()}
        self.arm = arm
        self.drop_percent = Decimal(str(drop_percent))
        self.seed = seed
        self.reference = {} if reference is None else reference
        self.counts = Counter(post_blasst_vv_candidates=0, post_blasst_vv_tiles_dropped=0)
        if arm == "baseline":
            self.counts.update(pure_off_diagonal_vv_tiles=0, pure_off_diagonal_vv_survivors=0)

    def start_layer(self, layer, previous, tile_size):
        self.drops = {}
        if self.arm == "baseline":
            self.layer_reference = self.reference[layer] = {}
            return
        self.layer_reference = self.reference[layer]
        if not self.layer_reference:
            return

        by_head = [[] for _ in range(next(iter(self.layer_reference.values()))[0].shape[1])]
        for query, (_, eligible) in self.layer_reference.items():
            for head, key in eligible:
                by_head[head].append((query, key))
        importance = {}
        if self.arm == "guided":
            relevance = previous["token_relevance"]
            importance = {query: sum(relevance[query * tile_size:(query + 1) * tile_size]) / tile_size
                          for query in self.layer_reference}
        for head, positions in enumerate(by_head):
            Random(f"{self.seed}:{self.arm}:{layer}:{head}").shuffle(positions)
            if self.arm == "guided":
                positions.sort(key=lambda position: importance[position[0]])
            budget = int(len(positions) * self.drop_percent / 100)
            self.counts["post_blasst_vv_candidates"] += len(positions)
            for query, key in positions[:budget]:
                self.drops.setdefault(query, []).append((head, key))

    def apply(self, query, skip, score_tiles):
        if query not in self.pure:
            return skip
        if self.arm == "baseline":
            prior_keys = sorted(key for key in self.pure if key < query)
            if not prior_keys:
                return skip
            reference_skip = skip.cpu()
            self.counts["pure_off_diagonal_vv_tiles"] += len(prior_keys) * reference_skip.shape[1]
            # A surviving diagonal gives every query its own key. Otherwise set aside
            # one surviving off-diagonal tile with a valid key for every query row.
            diagonal_visible = score_tiles[0, :, :, query, :].isfinite().any(-1).all(-1).cpu()
            eligible = []
            for head, mask in enumerate(reference_skip[0].tolist()):
                survivors = [key for key in prior_keys if not mask[key]]
                self.counts["pure_off_diagonal_vv_survivors"] += len(survivors)
                if survivors and (mask[query] or not diagonal_visible[head]):
                    keys = torch.tensor(survivors, device=score_tiles.device)
                    visible = score_tiles[0, head].index_select(1, keys).isfinite().any(-1).all(0).tolist()
                    anchor = next((key for key, valid in zip(survivors, visible) if valid), None)
                    # If no whole tile is a safe anchor, keep this query block out of the experiment.
                    survivors = [key for key in survivors if key != anchor] if anchor is not None else []
                eligible.extend((head, key) for key in survivors)
            if eligible:
                self.layer_reference[query] = (reference_skip, eligible)
                self.counts["post_blasst_vv_candidates"] += len(eligible)
            return skip

        reference = self.layer_reference.get(query)
        if reference is None:
            return skip
        reference_skip, eligible = reference
        heads = torch.tensor(sorted({head for head, _ in eligible}))
        keys = torch.tensor(sorted(key for key in self.pure if key <= query))
        baseline_skip = reference_skip[0, heads[:, None], keys].to(skip.device)
        matched_skip = skip.clone()
        matched_skip[0, heads.to(skip.device)[:, None], keys.to(skip.device)] = baseline_skip
        if drops := self.drops.get(query):
            drop_heads, drop_keys = zip(*drops)
            matched_skip[0, list(drop_heads), list(drop_keys)] = True
            self.counts["post_blasst_vv_tiles_dropped"] += len(drops)
        return matched_skip
