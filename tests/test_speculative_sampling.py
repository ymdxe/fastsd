import unittest
from unittest.mock import patch

import torch

from src.speculative_sampling import rejection_sample, sample_with_generator


class RejectionSampleTests(unittest.TestCase):
    def test_zero_residual_uses_current_target_row(self):
        accepted, correction = rejection_sample(
            [2, 0],
            torch.tensor([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
            torch.tensor([[2], [0]]),
            torch.ones(2, 1),
            uniforms=[0.0, 1.0],
            generator=torch.Generator().manual_seed(1),
            sample_correction=False,
        )
        self.assertEqual(accepted, 1)
        self.assertEqual(correction.tolist(), [0])

    def test_zero_residual_with_roundoff_and_out_of_support_proposal(self):
        accepted, correction = rejection_sample(
            [1],
            torch.tensor([[1.0, 0.0], [0.0, 1.0]]),
            torch.tensor([[0, 1]]),
            torch.tensor([[1.0, 1e-6]]),
            generator=torch.Generator().manual_seed(1),
        )
        self.assertEqual(accepted, 0)
        self.assertEqual(correction.tolist(), [0])

    def test_positive_residual_uses_normalized_difference(self):
        generator = torch.Generator().manual_seed(1)
        with patch("src.speculative_sampling.sample_with_generator", wraps=sample_with_generator) as sampler:
            accepted, correction = rejection_sample(
                [0],
                torch.tensor([[0.25, 0.0, 0.75], [0.0, 1.0, 0.0]]),
                torch.tensor([[0, 1]]),
                torch.tensor([[0.75, 0.25]]),
                uniforms=[0.9],
                generator=generator,
            )
        self.assertEqual(accepted, 0)
        self.assertEqual(correction.tolist(), [2])
        sampler.assert_called_once()
        torch.testing.assert_close(sampler.call_args.args[0], torch.tensor([0.0, 0.0, 1.0]))
        self.assertIs(sampler.call_args.kwargs["generator"], generator)


if __name__ == "__main__":
    unittest.main()
