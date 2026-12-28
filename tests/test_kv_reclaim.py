"""CPU checks for host-buffer lifetimes and target eviction accounting."""
import threading
import unittest
from unittest.mock import patch

import torch

from src.cache_transfer import PinnedBufferPool, _Lease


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
