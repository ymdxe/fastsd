"""Confirm each participating NPU can round-trip pinned KV asynchronously."""
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace

import torch
import torch_npu

from src.cache_transfer import CacheTransferManager
from src.gpu_device_mapping import npu_smi_chip_map
from src.cache_views import dynamic_cache_from_views
from src.minimal_prefetch import CudaH1Copy

physical = [int(x) for x in os.environ['FASTSD_TARGET_PHYSICAL_CARDS'].split(',')]
mask = [int(x) for x in os.environ['ASCEND_RT_VISIBLE_DEVICES'].split(',')]
chip_map = npu_smi_chip_map()
if [chip_map[logic][0] for logic in mask] != physical or torch.npu.device_count() != len(physical):
    raise ValueError('NPU mapping changed during preflight')
results = []
for rank, card in enumerate(physical):
    device = torch.device('npu', rank)
    torch.npu.set_device(device)
    manager = CacheTransferManager(device)
    values = torch.arange(1024, dtype=torch.float32).reshape(1, 1, 32, 32).to(device)
    cache = dynamic_cache_from_views([(values, values.clone())])
    stream = torch.npu.current_stream(device)
    manager.mark_computed(cache, producer_stream=stream)
    moved = manager.submit_d2h(cache)
    moved.copy_done.synchronize()
    driver = CudaH1Copy(device)
    size = driver.describe(moved.destination_cache)
    if size != 8192 or not driver.source_ready(moved.destination_cache):
        raise RuntimeError(f'{device}: wrong pinned KV source or unsignaled D2H')
    snapshot = SimpleNamespace(cache=moved.destination_cache)
    ticket = driver.allocate('prefetch-check', snapshot, size, time.monotonic())
    driver.submit(ticket)
    driver.finish(ticket)
    restored = driver.consume(ticket, stream)
    equal = all(item.device == device and torch.equal(item, values) for item in restored.to_legacy_cache()[0])
    if not (equal and driver.ready(ticket) and ticket.submitted_bytes == size):
        raise RuntimeError(f'{device}: pinned KV roundtrip failed')
    results.append(dict(device=str(device), physical_card=card, copied_bytes=size, roundtrip_equal=equal,
                        elapsed_ms=ticket.copy_start.elapsed_time(ticket.copy_done)))
    driver.release(ticket)
    manager.close()
Path(sys.argv[1]).write_text(json.dumps(dict(ranks=results))+'\n',encoding='utf8')
