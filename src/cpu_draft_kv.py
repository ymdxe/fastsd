"""NUMA-local KV storage for the single-owner CPU draft executor."""

from dataclasses import dataclass
from itertools import groupby

import torch
import torch.nn.functional as F


@dataclass
class _Row:
    index: int
    length: int = 0

    def get_seq_length(self):
        return self.length

    def crop(self, end_pos):
        self.length = min(self.length, end_pos)


class CpuDraftKV:
    """Keep K/V rows stable across joins, Verify waits and rollbacks.

    A slot key owns its row until reset removes it from the cache dictionary.
    Each layer grows independently so a resize never duplicates the full model KV.
    """

    def __init__(self):
        self.layers = []
        self.decode_batches = 0
        self.grouped_batches = 0
        self.decode_rows = 0
        self.decode_groups = 0

    def prepare(self, caches, pids, ranges, positions, block_size):
        used = {entry.index for entry in caches.values()}
        free = (i for i in range(len(used) + len(pids)) if i not in used)
        for pid in pids:
            if pid not in caches:
                caches[pid] = _Row(next(free))
        self.rows = [caches[pid].index for pid in pids]
        # Geometric growth avoids copying every layer for each joining lane.
        self.height = 1 << max(self.rows).bit_length()
        lengths = [cached + e - s for s, e, cached in ranges]
        self.width = ((max(lengths) + block_size - 1) // block_size) * block_size
        self.decode = positions.numel() == len(pids)
        if not self.decode:
            return

        # Reorder only Q/output; slice K/V directly from the shared bank.
        # Gaps in the active rows (waiting on RPC) split contiguous SDPA views.
        order = sorted(range(len(pids)), key=self.rows.__getitem__)
        self.order = torch.tensor(order) if order != list(range(len(pids))) else None
        self.inverse = self.order.argsort() if self.order is not None else None
        self.write_at = (torch.tensor(self.rows), slice(None), positions[0])
        self.groups = []
        for _, run in groupby(enumerate(order), key=lambda x: self.rows[x[1]] - x[0]):
            indices = [i for _, i in run]
            start = self.rows[indices[0]]
            lens = [lengths[i] for i in indices]
            width = max(lens)
            mask = None
            if min(lens) != width:
                # Convert once per forward, not once per decoder layer. Mask
                # stale tails from both rollback and physical-row reuse.
                invalid = torch.arange(width) >= torch.tensor(lens)[:, None]
                mask = torch.zeros(len(indices), width).masked_fill_(invalid, -torch.inf)[:, None, None, :]
            self.groups.append((slice(start, start + len(indices)), width, mask))
        self.decode_batches += 1
        self.grouped_batches += len(self.groups) < len(pids)
        self.decode_rows += len(pids)
        self.decode_groups += len(self.groups)

    def layer(self, index, k):
        rows, width = self.height, self.width
        if index == len(self.layers):
            self.layers.append(k.new_zeros((2, rows, k.size(1), width, k.size(-1))))
        bank = self.layers[index]
        if rows > bank.size(1) or width > bank.size(3):
            grown = k.new_zeros((2, max(rows, bank.size(1)), k.size(1), max(width, bank.size(3)), k.size(-1)))
            grown[:, :bank.size(1), :, :bank.size(3)].copy_(bank)
            self.layers[index] = bank = grown
        return bank.unbind(0)

    def attend(self, keys, values, q, k, v, scale, native_gqa):
        # As in prefill, never treat GQA heads as query positions.
        keys[self.write_at] = k.squeeze(0).transpose(0, 1)
        values[self.write_at] = v
        queries = q.transpose(0, 2)
        groups = queries.size(1) // keys.size(1)
        if self.order is not None:
            queries = queries.index_select(0, self.order)
        pieces = []
        offset = 0
        for rows, width, mask in self.groups:
            end = offset + rows.stop - rows.start
            kg, vg = keys[rows, :, :width], values[rows, :, :width]
            if groups > 1 and not native_gqa:
                kg = kg.repeat_interleave(groups, dim=1)
                vg = vg.repeat_interleave(groups, dim=1)
            pieces.append(F.scaled_dot_product_attention(
                queries[offset:end], kg, vg, attn_mask=mask, scale=scale,
                **({"enable_gqa": True} if native_gqa and groups > 1 else {}),
            ))
            offset = end
        output = pieces[0] if len(pieces) == 1 else torch.cat(pieces)
        if self.inverse is not None:
            output = output.index_select(0, self.inverse)
        return output.reshape(len(self.rows), -1)
