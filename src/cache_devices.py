"""Fence multi-device KV copies with the same logical ticket as single-device KV."""
from contextlib import contextmanager

from .cache_views import transfer_views
from .runtime import is_accelerator


def kv_layer_device(cache, layer, destination):
    devices = getattr(cache, "_fastsd_devices", ())
    if devices and destination.type != "cpu":
        return devices[layer % len(devices)]
    return destination


def record_cache_consumer(cache, runtime, stream, *, ready=None):
    devices = getattr(cache, "_fastsd_devices", ())
    pairs = cache.pool.layers if hasattr(cache, 'blocks') else transfer_views(cache)
    if not devices:
        for pair in pairs:
            for tensor in pair:
                tensor.record_stream(stream)
        return
    streams = {stream.device: stream}
    for pair in pairs:
        for tensor in pair:
            if tensor.device not in streams:
                peer_stream = runtime.current_stream(tensor.device)
                if ready is not None:
                    peer_stream.wait_event(ready)
                streams[tensor.device] = peer_stream
            tensor.record_stream(streams[tensor.device])


def kv_copy_stream(runtime, primary, peer_streams, device):
    if device == primary.device:
        return primary
    if device not in peer_streams:
        peer_streams[device] = runtime.Stream(device=device)
    return peer_streams[device]


@contextmanager
def kv_copy_group(runtime, primary, peer_streams, *, dependency=None, sharded=False):
    """Join peer copies onto the primary stream, even on partial submission."""
    active = {}
    if sharded and dependency is None:
        dependency = runtime.Event()
        dependency.record(primary)

    def submit(source, target, stream):
        target.copy_(source, non_blocking=True)
        if is_accelerator(source.device):
            source.record_stream(stream)
        if is_accelerator(target.device):
            target.record_stream(stream)

    def copy(source, target):
        if not sharded:
            submit(source, target, primary)
            return
        device = target.device if target.device.type != "cpu" else source.device
        stream = kv_copy_stream(runtime, primary, peer_streams, device)
        if device != primary.device and device not in active:
            stream.wait_event(dependency)
            active[device] = stream
        with runtime.stream(stream):
            submit(source, target, stream)

    try:
        yield copy
    finally:
        for stream in active.values():
            event = runtime.Event()
            event.record(stream)
            primary.wait_event(event)
