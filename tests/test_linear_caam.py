import unittest

import torch
from torch import nn

from twinlitenetng.model import LinearCAAMProjection, PixelRMSNorm, SingleLiteNetPlus, TwinLiteNetPlus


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
