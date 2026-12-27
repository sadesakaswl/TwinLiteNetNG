import random
import unittest
from dataclasses import replace

import torch

from twinlitenetng.data import prepare_cuda_batch, prepare_sample
from twinlitenetng.settings import Hyperparameters


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
class BatchTest(unittest.TestCase):
    def test_seeded_batch(self):
        self.addCleanup(random.setstate, random.getstate())
        generator = torch.Generator().manual_seed(7)

        def pixels(*shape):
            return torch.randint(256, shape, dtype=torch.uint8, generator=generator, pin_memory=True)

        da = torch.ones(1, 24, 40, dtype=torch.uint8, pin_memory=True)
        da[:, :, 20:] = 255
        ll = torch.zeros(1, 48, 80, dtype=torch.uint8, pin_memory=True)
        ll[:, 12:36, 15:18] = 255
        batch = [(str(i), pixels(3, 48, 80), (da, ll)) for i in range(4)]
        hyp = Hyperparameters(height_crop=33, width_crop=55, prob_crop=0.5, prob_bilateral=0.5, prob_gaussian=0.5)
        for training in (True, False):
            warm = replace(hyp, prob_bilateral=1, prob_gaussian=1)
            prepare_cuda_batch(batch, "cuda", warm, training)
            torch.cuda.synchronize()
            for seed, count in ((2, 4), (5, 4), (11, 1)):
                random.seed(seed)
                with torch._dynamo.config.patch(error_on_recompile=True):
                    mode = torch.cuda.get_sync_debug_mode()
                    try:
                        torch.cuda.set_sync_debug_mode("error")
                        paths, photos, heads = prepare_cuda_batch(batch[:count], "cuda", hyp, training, full_batch=4)
                    finally:
                        torch.cuda.set_sync_debug_mode(mode)
                state = random.getstate()
                random.seed(seed)
                self.assertEqual(paths, tuple(row[0] for row in batch[:count]))
                self.assertEqual(len(photos), count)
                for i, (_, image, masks) in enumerate(batch[:count]):
                    expected, targets = prepare_sample(image.cuda(), tuple(m.cuda() for m in masks), hyp, training)
                    torch.testing.assert_close(photos[i], expected, atol=1, rtol=0)
                    for actual, target in zip(heads, targets, strict=True):
                        self.assertLess((actual[i] != target).float().mean().item(), 1e-4)
                self.assertEqual(random.getstate(), state)
