import unittest
from copy import deepcopy
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from twinlitenetng.model import CAAM, LinearCAAMProjection, PixelRMSNorm, SingleLiteNetPlus, TwinLiteNetPlus


def reference_attention(query: Tensor, key: Tensor, value: Tensor, **_kwargs: float) -> Tensor:
    logits = torch.matmul(query, key.transpose(-2, -1))
    return torch.matmul(F.softmax(logits, dim=-1), value)


class AttentionTests(unittest.TestCase):
    def test_caam_matches_reference_forward_and_backward(self) -> None:
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)

        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(0)
            caam = CAAM(16, 5, (2, 4)).double().eval()
            reference_caam = deepcopy(caam)
            inputs = torch.randn(2, 16, 6, 8, dtype=torch.float64, requires_grad=True)
            reference_inputs = inputs.detach().clone().requires_grad_()

            output = caam(inputs)
            with patch("twinlitenetng.model.F.scaled_dot_product_attention", side_effect=reference_attention) as attention:
                reference_output = reference_caam(reference_inputs)
            attention.assert_called_once()
            torch.testing.assert_close(output, reference_output)

            grad_output = torch.randn_like(output)
            output.backward(grad_output)
            reference_output.backward(grad_output)

        torch.testing.assert_close(inputs.grad, reference_inputs.grad)
        for (name, param), reference_param in zip(caam.named_parameters(), reference_caam.parameters(), strict=True):
            with self.subTest(parameter=name):
                self.assertIsNotNone(param.grad)
                torch.testing.assert_close(param.grad, reference_param.grad)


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
            broadcast = CAAM(12, 5, (2, 4)).double().eval()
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


class LinearCAAMTests(unittest.TestCase):
    def setUp(self) -> None:
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)

    @torch.no_grad()
    def test_projection_normalizes_channels_and_adds_bias_before_silu(self) -> None:
        projection = LinearCAAMProjection(4, 2)
        projection[1].bias.copy_(torch.tensor([0.5, -0.5]))
        x = torch.randn(2, 4, 3, 5)
        z = projection[0](x.movedim(1, -1))
        rms = (z.square().mean(dim=-1, keepdim=True) + 1e-5).sqrt()
        expected = nn.functional.silu(z / rms + projection[1].bias)
        torch.testing.assert_close(projection(x), expected.movedim(-1, 1))

    @torch.no_grad()
    def test_default_models_use_linear_caam(self) -> None:
        x = torch.randn(1, 3, 32, 64)
        for model_type, head_count in ((SingleLiteNetPlus, 1), (TwinLiteNetPlus, 2)):
            with self.subTest(model=model_type.__name__):
                model = model_type().eval()
                for name in ("conv_cam", "gcn.conv1", "fuse", "conv_out.0"):
                    self.assertIsInstance(model.caam.get_submodule(name), nn.Linear)
                self.assertEqual(
                    tuple(type(layer) for layer in model.conv_caam),
                    (nn.Linear, PixelRMSNorm, nn.SiLU),
                )
                outputs = model(x)
                if head_count == 1:
                    self.assertIsInstance(outputs, torch.Tensor)
                    outputs = (outputs,)
                else:
                    self.assertIsInstance(outputs, tuple)
                self.assertEqual(len(outputs), head_count)
                for logits in outputs:
                    self.assertEqual(logits.shape, (1, 2, 32, 64))
                    self.assertTrue(torch.isfinite(logits).all())
