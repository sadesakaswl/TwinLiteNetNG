import unittest

import torch
from torch import nn

from twinlitenetng.model import CAAM, SingleLiteNetPlus, TwinLiteNetPlus


class LinearCAAMTests(unittest.TestCase):
    def setUp(self) -> None:
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)

    def test_linear_caam_matches_mapped_convolutions(self) -> None:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            # Use distinct feature, class and bin counts to catch wrong-axis mixers.
            conv = CAAM(12, 5, (2, 4), nn.BatchNorm2d).double().eval()
            linear = CAAM(12, 5, (2, 4), nn.BatchNorm2d, linear=True).double().eval()
            converted = {
                name: value.flatten(1) if value.ndim == 4 else value
                for name, value in conv.state_dict().items()
            }
            linear.load_state_dict(converted, strict=True)

            x = torch.randn(2, 12, 6, 8, dtype=torch.float64, requires_grad=True)
            linear_x = x.detach().clone().requires_grad_()
            expected = conv(x)
            actual = linear(linear_x)
            torch.testing.assert_close(actual, expected)

            grad = torch.randn_like(expected)
            expected.backward(grad)
            actual.backward(grad)
            torch.testing.assert_close(linear_x.grad, x.grad)
            for name, param in conv.named_parameters():
                with self.subTest(parameter=name):
                    self.assertIsNotNone(param.grad)
                    expected_grad = param.grad.flatten(1) if param.ndim == 4 else param.grad
                    torch.testing.assert_close(linear.get_parameter(name).grad, expected_grad)

    @torch.no_grad()
    def test_projection_routing_and_head_outputs(self) -> None:
        x = torch.randn(1, 3, 32, 64)
        for model_type, head_count in ((SingleLiteNetPlus, 1), (TwinLiteNetPlus, 2)):
            with self.subTest(model=model_type.__name__):
                baseline = model_type("nano").eval()
                muon = model_type("muon-nano").eval()
                for name in ("conv_cam", "gcn.conv1", "fuse", "conv_out.0"):
                    self.assertIsInstance(baseline.caam.get_submodule(name), nn.Conv2d)
                    self.assertIsInstance(muon.caam.get_submodule(name), nn.Linear)
                self.assertEqual(baseline.conv_caam.conv.kernel_size, (3, 3))
                self.assertEqual(
                    tuple(type(layer) for layer in muon.conv_caam),
                    (nn.Linear, nn.LayerNorm, nn.SiLU),
                )
                outputs = muon(x)
                if head_count == 1:
                    self.assertIsInstance(outputs, torch.Tensor)
                    outputs = (outputs,)
                else:
                    self.assertIsInstance(outputs, tuple)
                self.assertEqual(len(outputs), head_count)
                for logits in outputs:
                    self.assertEqual(logits.shape, (1, 2, 32, 64))
                    self.assertTrue(torch.isfinite(logits).all())
