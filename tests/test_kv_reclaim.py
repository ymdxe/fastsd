"""CPU checks for host-buffer lifetimes and target eviction accounting."""
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import torch

from src.cache_transfer import PinnedBufferPool, _Lease
from src.cache_residency import CPU_RESIDENT, GPU_RESIDENT, ResidencyManager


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
