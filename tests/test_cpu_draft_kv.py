import unittest

import torch

from src.cpu_draft_kv import CpuDraftKV


class GroupedDecodeTest(unittest.TestCase):
    def test_bf16_rollback_excludes_stale_rows(self):
        bank = CpuDraftKV()
        bank.prepare({}, [3, 4], [(0, 1, 6), (1, 2, 10)], torch.tensor([[6, 10]]), 16)
        generator = torch.Generator().manual_seed(2026)
        q, k = torch.randn(2, 1, 8, 2, 64, generator=generator, dtype=torch.bfloat16)
        v = torch.randn(2, 8, 64, generator=generator, dtype=torch.bfloat16)
        keys, values = bank.layer(0, k)
        keys.normal_(generator=generator)
        values.normal_(generator=generator)
        values[0, :, 7:].fill_(1000)
        result = bank.attend(keys, values, q, k, v, 0.125, False)
        reference = torch.cat([
            torch.nn.functional.scaled_dot_product_attention(
                q[:, :, i:i+1], keys[i:i+1, :, :n], values[i:i+1, :, :n])
            for i, n in enumerate([7, 11])
        ]).reshape(2, -1)
        torch.testing.assert_close(result, reference, atol=0.016, rtol=0.016)
