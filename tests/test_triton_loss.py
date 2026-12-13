import unittest
from unittest.mock import patch

import torch

from twinlitenetng.data import LABEL_SIZE, PAD_ROWS
from twinlitenetng.losses import SegmentationLoss
from twinlitenetng.settings import Hyperparameters


@unittest.skipUnless(torch.cuda.is_available() and torch.version.cuda, "requires NVIDIA CUDA")
class TritonLossTests(unittest.TestCase):
    def test_loss_and_first_order_gradients(self) -> None:
        from twinlitenetng.triton_loss import FusedSegmentationLoss

        generator = torch.Generator(device="cuda").manual_seed(7)
        h, w = LABEL_SIZE
        shape = (2, 2, h + 2 * PAD_ROWS, w)
        for task, layout, scale in (("both", torch.contiguous_format, 1),
                                    ("LL", torch.channels_last, 18)):
            with self.subTest(task=task):
                masks = torch.rand((2, h, w), generator=generator, device="cuda") < 0.01
                targets = (masks, ~masks) if task == "both" else (torch.zeros_like(masks),)
                logits = tuple((torch.randn(shape, generator=generator, device="cuda") * scale)
                               .contiguous(memory_format=layout).requires_grad_() for _ in targets)
                hyp = Hyperparameters()
                expected = SegmentationLoss(hyp, task)(logits, targets)
                with patch.object(SegmentationLoss, "forward", side_effect=AssertionError("unexpected fallback")):
                    actual = FusedSegmentationLoss(hyp, task)(logits, targets)
                torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)

                def gradients(loss):
                    return torch.autograd.grad(0.63 * loss[0] + 1.17 * loss[1], logits)

                grads = gradients(actual)
                torch.testing.assert_close(grads, gradients(expected), rtol=2e-4, atol=2e-10)
                for grad in grads:
                    self.assertFalse(grad[:, :, :PAD_ROWS].any())
                    self.assertFalse(grad[:, :, -PAD_ROWS:].any())

    def test_one_hot_fallback(self) -> None:
        from twinlitenetng.triton_loss import FusedSegmentationLoss

        logits = (torch.randn(1, 2, 32, 16, device="cuda"),)
        targets = (torch.zeros(1, 2, 32 - 2 * PAD_ROWS, 16, device="cuda"),)
        targets[0][:, 0] = 1
        hyp = Hyperparameters()
        torch.testing.assert_close(FusedSegmentationLoss(hyp, "DA")(logits, targets),
                                   SegmentationLoss(hyp, "DA")(logits, targets))
