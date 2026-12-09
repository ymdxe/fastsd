"""Bounded device residency for the official verifier's persistent client KV slots."""

from collections import OrderedDict
from time import perf_counter, time_ns

from tp import ShardedSlots

import torch


def empty_stats():
    return dict(evictions=0, restores=0, h2d_bytes=0, d2h_bytes=0,
                io_stall_ms_total=0.0, io_stall_count=0,
                exposed_h2d_stall_ms=0.0, io_stall_available=True)


class LRUSlots:
    def __init__(self, sample, capacity, *, synchronize, observe_copy=None):
        samples = (sample,) if isinstance(sample, torch.Tensor) else tuple(sample)
        self.device_slots = tuple(tensor.new_empty((capacity, 2, *tensor.shape)) for tensor in samples)
        self.available = list(range(capacity))
        self.resident = OrderedDict()
        self.backing = {}
        self.dirty = set()
        self.synchronize = synchronize
        self.observe_copy = observe_copy
        self.stats = {}
        self.writing = False
        self.slot_bytes = sum(2 * tensor.numel() * tensor.element_size() for tensor in samples)
        self.request_ids = {}
        self.valid_lengths = {}

    def begin(self, requests):
        self.stats = {request.client_idx: empty_stats() for request in requests}
        self.writing = False
        for request in requests:
            if request.prefill:
                self.release(request.client_idx)
                self.request_ids[request.client_idx] = request.req_idx

    def release(self, client, req_idx=None):
        if req_idx is not None and self.request_ids.get(client) != req_idx:
            return False
        self.request_ids.pop(client, None)
        self.valid_lengths.pop(client, None)
        self.backing.pop(client, None)
        self.dirty.discard(client)
        slot = self.resident.pop(client, None)
        if slot is not None:
            self.available.append(slot)
        return True

    def commit_length(self, client, length):
        if not 0 < length <= self.device_slots[0].size(-2):
            raise ValueError("invalid committed SpecEdge KV length")
        self.valid_lengths[client] = length

    def prefix(self, slot, client):
        length = self.valid_lengths.get(client)
        return tuple(shard[slot, ..., :length, :] for shard in self.device_slots)

    def observe(self, direction, client, started, elapsed, nbytes):
        if self.observe_copy is not None:
            self.observe_copy(direction, client, self.request_ids.get(client), nbytes, started, elapsed)

    def slot(self, client):
        if client in self.resident:
            self.resident.move_to_end(client)
            slot = self.resident[client]
        else:
            stats = self.stats[client]
            if self.available:
                slot = self.available.pop()
            else:
                victim, slot = self.resident.popitem(last=False)
                if victim in self.dirty:
                    source = self.prefix(slot, victim)
                    nbytes = sum(tensor.numel() * tensor.element_size() for tensor in source)
                    host = self.backing.get(victim)
                    if host is None or host[0].shape != source[0].shape:
                        host = tuple(torch.empty(tensor.shape, device="cpu", dtype=tensor.dtype) for tensor in source)
                        self.backing[victim] = host
                    self.synchronize()
                    started = perf_counter()
                    started_epoch = time_ns()
                    for dest, origin in zip(host, source):
                        dest.copy_(origin)
                    self.synchronize()
                    elapsed = (perf_counter() - started) * 1000
                    self.observe("d2h", victim, started_epoch, elapsed, nbytes)
                    stats["io_stall_ms_total"] += elapsed
                    stats["io_stall_count"] += 1
                    self.dirty.remove(victim)
                    stats["d2h_bytes"] += nbytes
                stats["evictions"] += 1
            if not self.writing:
                self.synchronize()
                started = perf_counter()
                started_epoch = time_ns()
                host = self.backing[client]
                for dest, origin in zip(self.prefix(slot, client), host):
                    dest.copy_(origin)
                self.synchronize()
                elapsed = (perf_counter() - started) * 1000
                nbytes = sum(tensor.numel() * tensor.element_size() for tensor in host)
                self.observe("h2d", client, started_epoch, elapsed, nbytes)
                stats["restores"] += 1
                stats["h2d_bytes"] += nbytes
                stats["io_stall_ms_total"] += elapsed
                stats["io_stall_count"] += 1
                stats["exposed_h2d_stall_ms"] += elapsed
            self.resident[client] = slot
        if self.writing:
            self.dirty.add(client)
        return tuple(shard[slot] for shard in self.device_slots)


class SlotView:
    def __init__(self, slots, component):
        self.slots = slots
        self.component = component

    def __getitem__(self, key):
        layers, client, *dimensions = key
        shards = self.slots.slot(int(client))
        views = tuple(shard[(self.component, layers, *dimensions)] for shard in shards)
        return views[0] if len(views) == 1 else ShardedSlots(views)


class BatchResponses:
    def __init__(self, queue):
        self.queue = queue
        self.pending = []

    def put(self, value):
        self.pending.append(value)

    def flush(self, stats):
        for payload, client in self.pending:
            self.queue.put(((*payload, stats.get(client, empty_stats())), client))
        self.pending.clear()
