import unittest
from copy import deepcopy
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from twinlitenetng.model import CAAM


class CAAMBroadcastTests(unittest.TestCase):
    def setUp(self) -> None:
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)

    def test_broadcast_matches_repeat(self) -> None:
        num_bins = 8

        def repeat_before_projection(
            _module: nn.Module, args: tuple[torch.Tensor, ...]
        ) -> tuple[torch.Tensor, ...]:
            (features,) = args
            self.assertEqual(features.shape, (2, 1, 5, 12))
            return (features.repeat(1, num_bins, 1, 1),)

        with torch.random.fork_rng(devices=[]), sdpa_kernel(SDPBackend.MATH):
            torch.random.default_generator.manual_seed(0)
            for linear in (False, True):
                with self.subTest(linear=linear):
                    broadcast = CAAM(12, 5, (2, 4), nn.BatchNorm2d, linear=linear).double().eval()
                    repeat = deepcopy(broadcast)
                    x = torch.randn(2, 12, 6, 12, dtype=torch.float64, requires_grad=True)
                    ref_x = x.detach().clone().requires_grad_()

                    # Restore the old repeat-then-project path; expand is then a no-op.
                    with repeat.proj_value.register_forward_pre_hook(repeat_before_projection):
                        expected = repeat(ref_x)
                    with patch.object(F, "scaled_dot_product_attention", wraps=F.scaled_dot_product_attention) as sdpa:
                        actual = broadcast(x)
                    sdpa.assert_called_once()
                    value = sdpa.call_args.args[2]
                    self.assertEqual(value.shape, (2, num_bins, 5, 6))
                    self.assertEqual(value.stride(1), 0)
                    self.assertEqual(value.stride(-1), 1)
                    torch.testing.assert_close(actual, expected)

                    grad = torch.randn_like(expected)
                    expected.backward(grad)
                    actual.backward(grad)
                    torch.testing.assert_close(x.grad, ref_x.grad)
                    for name, parameter in broadcast.named_parameters():
                        with self.subTest(parameter=name):
                            ref_grad = repeat.get_parameter(name).grad
                            self.assertIsNotNone(ref_grad)
                            self.assertIsNotNone(parameter.grad)
                            torch.testing.assert_close(parameter.grad, ref_grad)
