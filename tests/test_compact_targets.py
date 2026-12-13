import unittest
from unittest.mock import patch

import torch

from twinlitenetng.data import PAD_ROWS, _prepare_sample, prepare_cuda_batch
from twinlitenetng.losses import SegmentationLoss
from twinlitenetng.settings import Hyperparameters


class CompactTargetTests(unittest.TestCase):
    def test_prepare_sample_does_not_stack_onehot_in_compact_mode(self) -> None:
        image = torch.zeros(3, 2, 3, dtype=torch.uint8)
        mask = torch.tensor([[[0, 1, 2], [255, 0, 1]]], dtype=torch.uint8)
        with patch("twinlitenetng.data.LABEL_SIZE", (2, 3)), patch(
            "twinlitenetng.data.torch.stack", wraps=torch.stack
        ) as stack:
            _, targets = _prepare_sample(image, (mask,), Hyperparameters(), False, compact_targets=True)
        stack.assert_not_called()
        (target,) = targets
        torch.testing.assert_close(target, mask[0] > 1, rtol=0, atol=0)

    def test_batch_preserves_sample_and_head_order_with_smaller_storage(self) -> None:
        image = torch.arange(24, dtype=torch.uint8).reshape(3, 2, 4)
        da = torch.tensor([[[1, 2], [1, 2]]], dtype=torch.uint8)
        ll = torch.tensor([[[255, 255], [0, 0]]], dtype=torch.uint8)
        batch = [("second", image, (da, ll)), ("first", image.flip(-1), (ll, da))]
        hyp = Hyperparameters()
        h, w = 4, 6
        with patch("twinlitenetng.data.LABEL_SIZE", (h, w)):
            paths, images, targets = prepare_cuda_batch(batch, "cpu", hyp, False, compact_targets=True)
            default_paths, default_images, dense = prepare_cuda_batch(batch, "cpu", hyp, False)
        self.assertEqual(paths, ("second", "first"))
        self.assertEqual(paths, default_paths)
        torch.testing.assert_close(images, default_images, rtol=0, atol=0)
        self.assertIsInstance(targets, tuple)
        left = torch.tensor([[False, True], [True, False]])
        right = torch.ones_like(left)
        for head, (compact, legacy) in enumerate(zip(targets, dense, strict=True)):
            self.assertEqual(compact.shape, (2, h, w))
            self.assertEqual(compact.dtype, torch.bool)
            self.assertEqual(compact.device.type, "cpu")
            self.assertEqual(legacy.shape, (2, 2, h, w))
            self.assertEqual(legacy.dtype, torch.float32)
            torch.testing.assert_close(compact[:, 0, 0], left[head])
            torch.testing.assert_close(compact[:, 0, -1], right[head])
            torch.testing.assert_close(legacy, torch.stack((~compact, compact), dim=1).float(), rtol=0, atol=0)
            self.assertEqual(compact.untyped_storage().nbytes(), 2 * h * w)
            self.assertEqual(legacy.untyped_storage().nbytes(), 8 * compact.untyped_storage().nbytes())

    def test_loss_and_logit_gradients_match_exactly(self) -> None:
        shape = (2, 3, 5)
        generator = torch.Generator().manual_seed(7)
        mixed = torch.rand(shape, generator=generator) > 0.7
        background = torch.zeros_like(mixed)
        foreground = torch.ones_like(mixed)
        for task, targets in (("both", (mixed, background)), ("DA", (foreground,)), ("LL", (mixed,))):
            with self.subTest(task=task):
                loss = SegmentationLoss(Hyperparameters(), task)
                logits = tuple(
                    torch.randn(2, 2, shape[1] + 2 * PAD_ROWS, shape[2], generator=generator, requires_grad=True)
                    for _ in targets
                )
                legacy_logits = tuple(logit.detach().clone().requires_grad_() for logit in logits)
                dense = tuple(torch.stack((~target, target), dim=1).float() for target in targets)
                actual = loss(logits, targets)
                expected = loss(legacy_logits, dense)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                for i, (actual_term, expected_term) in enumerate(zip(actual, expected, strict=True)):
                    retain_graph = i == 0
                    actual_grads = torch.autograd.grad(actual_term, logits, retain_graph=retain_graph)
                    expected_grads = torch.autograd.grad(expected_term, legacy_logits, retain_graph=retain_graph)
                    torch.testing.assert_close(actual_grads, expected_grads, rtol=0, atol=0)
