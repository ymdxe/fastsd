"""CPU checks for host-buffer lifetimes and target eviction accounting."""
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from src.cache_protocol import CacheSnapshot
from src.cache_residency import CPU_RESIDENT, GPU_RESIDENT, ResidencyManager
from src.cache_transfer import CacheTransferManager, PinnedBufferPool, _Lease, _SlabArena
from src.cache_views import dynamic_cache_from_views


class ClaimTests(unittest.TestCase):
    def test_foreground_rechecks_background_claim_and_rollback(self):
        manager = ResidencyManager(budget_bytes=300, victim_policy="lru")
        for pid in range(3):
            manager.note_created(pid, nbytes=100)
        preempt = threading.Event()
        def claim(extra, cancel=None, physical=0):
            return manager.claim_eviction(1, extra=extra, limit=300, exclude={0},
                                          physical_shortfall=physical, cancelled=cancel)

        with ThreadPoolExecutor(max_workers=1) as background:
            victim, _, _ = background.submit(claim, 90, preempt.is_set).result()
            self.assertEqual(victim.pid, 1)
            self.assertEqual(manager.used_bytes(), 300)
            preempt.set()
            # Foreground cannot double-spend a pending release or reuse its storage.
            self.assertEqual(claim(90)[:2], (None, 90))
            self.assertEqual(manager.committed_eviction_bytes(), 100)
            self.assertIsNone(background.submit(claim, 200, preempt.is_set).result()[0])
            manager.force_state(victim.pid, GPU_RESIDENT)  # D2H submission failed
            self.assertEqual(manager.committed_eviction_bytes(), 0)
            retry, _, _ = claim(90)
            self.assertIs(retry, victim)
            manager.transition(retry.pid, CPU_RESIDENT)
            self.assertEqual(claim(90)[:2], (None, 0))
            self.assertEqual(manager.committed_eviction_bytes(), 0)

    def test_concurrent_claims_charge_once_but_never_credit_physical_guard(self):
        manager = ResidencyManager(budget_bytes=300)
        for pid in range(3):
            manager.note_created(pid, nbytes=100)
        barrier = threading.Barrier(2)
        def claim():
            barrier.wait(timeout=5)
            return manager.claim_eviction(1, extra=90, limit=300, exclude={0},
                                          physical_shortfall=0, cancelled=None)
        with ThreadPoolExecutor(max_workers=2) as workers:
            futures = [workers.submit(claim) for _ in range(2)]
            results = [f.result() for f in futures]
        self.assertEqual(sorted(r[1] for r in results), [0, 90])
        self.assertEqual(manager.committed_eviction_bytes(), 100)
        guard = manager.emergency_free_bytes
        shortage = manager.deficit_bytes(0, guard_free_bytes=guard - 50)
        self.assertEqual(shortage, 50)
        other, _, _ = manager.claim_eviction(1, extra=90, limit=300, exclude={0},
                                             physical_shortfall=shortage, cancelled=None)
        self.assertIsNotNone(other)
        self.assertEqual(manager.committed_eviction_bytes(), 200)
        manager.release(other.pid)
        self.assertEqual(manager.committed_eviction_bytes(), 100)
        self.assertEqual(manager.state_of(0), GPU_RESIDENT)


class BufferTests(unittest.TestCase):
    @patch.object(torch.Tensor, "pin_memory", lambda tensor, device: tensor)
    @patch("src.cache_transfer.is_pinned_for", lambda tensor, device: True)
    def test_valid_prefix_roundtrip_across_four_mib(self):
        # Only substitute device allocation and stream timing. Real CPU tensors
        # exercise the transfer tickets, copy_ calls, and pinned lease fences.
        waits = []
        recorded = []

        class Fence(threading.Event):
            query = threading.Event.is_set

            def record(self, stream):
                recorded.append(self)

        empty_like = torch.empty_like
        manager = CacheTransferManager("cuda:0")
        manager.pool = PinnedBufferPool(128 << 20, device="npu")
        manager.runtime = SimpleNamespace(
            Stream=lambda device: SimpleNamespace(wait_event=waits.append),
            stream=nullcontext, Event=lambda enable_timing: Fence())
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            storage = torch.empty((2, 1, 32, 2048, 128), dtype=dtype)
            storage.view(torch.uint8).random_(256)
            for length in (480, 512, 513, 544, 1624, 2022):
                with self.subTest(dtype=dtype, length=length):
                    pair = storage[:, :, :, :length].unbind()
                    cache = dynamic_cache_from_views([pair])
                    # Indexed CPU keeps the two endpoints distinct for _prepare.
                    down = manager._prepare(CacheSnapshot.capture(cache), torch.device("cpu:0"), "offload")
                    manager._advance(down, all_chunks=True)
                    with patch("torch.empty_like", lambda t, device: empty_like(t)):
                        up = manager.submit_h2d(down.destination_cache)
                    self.assertIs(waits.pop(), down.copy_done)
                    lease = down.destination_cache._fastsd_pinned_lease
                    self.assertEqual(lease.events, recorded[-2:])
                    for ticket in (down, up):
                        self.assertEqual(ticket.next_chunk, 2)
                        self.assertEqual(ticket.submitted_bytes, 2 * pair[0].nbytes)
                        self.assertEqual(ticket.destination_cache.get_seq_length(), length)
                        for expected, actual in zip(pair, ticket.destination_cache.to_legacy_cache()[0], strict=True):
                            self.assertTrue(torch.equal(expected.view(torch.uint8), actual.view(torch.uint8)))
                    down.copy_done.set()
                    manager.poll_completed()
                    self.assertFalse(lease.ready())
                    up.copy_done.set()
                    manager.poll_completed()
                    self.assertTrue(lease.ready())
                    del ticket, down, up, lease
        manager.close()

    @patch("src.cache_transfer.is_pinned_for", lambda tensor, device: True)
    def test_throttled_prefetch_splits_heads_before_sequence(self):
        manager = CacheTransferManager("cuda:0", chunk_bytes=4096, speculative_chunk_bytes=2048)
        src = torch.randn(1, 4, 128, 4)
        cache = dynamic_cache_from_views([(src, -src)])
        manager.gpu_arena = _SlabArena(torch.empty(2 * src.nbytes, dtype=torch.uint8))
        ticket = manager._prepare(CacheSnapshot.capture(cache), manager.device, "prefetch")
        self.assertEqual([tuple(a.shape) for a, _ in ticket.chunks], [(1, 1, 128, 4)] * 8)
        manager.retire(ticket)
        manager.poll_completed()
        self.assertEqual(manager.speculative_bytes, 0)
        manager.close()

    @patch.object(torch.Tensor, "pin_memory", lambda tensor, device: tensor)
    def test_backing_capacity_and_both_copy_fences(self):
        for heads, width, dtype in [(8, 128, torch.bfloat16), (32, 64, torch.float16),
                                    (2, 128, torch.float32)]:
            with self.subTest(heads=heads, width=width, dtype=dtype):
                source = torch.empty((1, heads, 128, width), dtype=dtype)
                capacity = source.numel() * source.element_size()
                pool = PinnedBufferPool(capacity, device="npu")
                first = _Lease()
                a = pool.acquire(source[:, :, :65], first)
                b = pool.acquire(source[:, :, :66], first)
                self.assertNotEqual(a.data_ptr(), b.data_ptr())
                self.assertEqual(first.misses, 2)
                self.assertTrue(a.is_contiguous())
                self.assertEqual(a.numel(), heads * 65 * width)
                class Fence(threading.Event):
                    query = threading.Event.is_set
                write, read = Fence(), Fence()
                first.events.extend((write, read))
                pool.release(first)
                write.set()
                pool.collect()
                self.assertEqual(pool.bytes, 0)
                read.set()
                pool.collect()
                self.assertEqual(pool.bytes, capacity)
                second = _Lease()
                longer = pool.acquire(source[:, :, :127], second)
                self.assertEqual(longer.data_ptr(), a.data_ptr())
                self.assertEqual(longer.shape, (1, heads, 127, width))
                self.assertTrue(longer.is_contiguous())
                self.assertEqual(second.hits, 1)
                self.assertEqual(pool.bytes, 0)
                pool.release(second)
                pool.close()
                self.assertEqual(pool.bytes, 0)
