import unittest

import torch
from torch import nn
from torch.nn import functional as F

from twinlitenetng.model import (
    ConvNormAct,
    DepthwiseESP,
    Encoder,
    PixelRMSNorm,
    SingleLiteNetPlus,
    StrideESP,
    TwinLiteNetPlus,
)
from twinlitenetng.settings import MODEL_CONFIGS


class EncoderTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_encoder_stages_and_normalization(self):
        for size, config in MODEL_CONFIGS.items():
            with self.subTest(size=size):
                model = TwinLiteNetPlus(size)
                encoder = model.encoder
                self.assertIs(type(model.caam.conv_out[1]), nn.RMSNorm)
                self.assertFalse(any(isinstance(m, nn.BatchNorm2d) for m in model.modules()))
                for layer in (encoder.level1, encoder.b1, encoder.b2, encoder.b3):
                    self.assertIsInstance(layer, ConvNormAct)
                    self.assertEqual(list(map(type, layer)), [nn.Conv2d, PixelRMSNorm, nn.SiLU])
                for down, stage, depth in (
                    (encoder.level2_0, encoder.level2, config["p"]),
                    (encoder.level3_0, encoder.level3, config["q"]),
                ):
                    self.assertIsInstance(down, StrideESP)
                    self.assertIsInstance(stage, nn.Sequential)
                    self.assertEqual(list(map(type, stage)), [DepthwiseESP] * depth)

    @torch.no_grad()
    def test_esp_branches_and_residual(self):
        x = torch.randn(1, 16, 17, 25)
        for block in (StrideESP(16, 32), DepthwiseESP(16)):
            reduced = block.reduce(x)
            self.assertIsInstance(block.norm, PixelRMSNorm)
            self.assertIsInstance(block.branches, nn.ModuleList)
            parts = []
            for rate, branch in zip((1, 2, 4, 8, 16), block.branches, strict=True):
                if isinstance(block, DepthwiseESP):
                    self.assertIsInstance(branch, nn.Sequential)
                    conv, pointwise = branch
                    self.assertEqual(conv.groups, conv.in_channels)
                    self.assertEqual(pointwise.kernel_size, (1, 1))
                else:
                    conv = branch
                self.assertIsInstance(conv, nn.Conv2d)
                self.assertEqual(conv.dilation, (rate, rate))
                part = branch(reduced)
                parts.append(part if rate <= 2 else parts[-1] + part)
            fused = torch.cat(parts, dim=1)
            if isinstance(block, DepthwiseESP):
                fused = fused + x
            torch.testing.assert_close(block(x), F.silu(block.norm(fused)))

    @torch.no_grad()
    def test_encoder_returns_pooled_rgb_skips(self):
        encoder = Encoder("nano")
        for h, w in ((61, 93), (64, 96)):
            image = torch.randn(2, 3, h, w)
            encoded, fine, coarse = encoder(image)
            half = F.avg_pool2d(image, 3, 2, 1)
            torch.testing.assert_close(fine, half)
            torch.testing.assert_close(coarse, F.avg_pool2d(half, 3, 2, 1))
            self.assertEqual(encoded.shape, (2, 16, (h + 7) // 8, (w + 7) // 8))

    @torch.no_grad()
    def test_training_output_is_independent_of_batch_companions(self):
        model = SingleLiteNetPlus("nano").train()
        x = torch.randn(2, 3, 64, 96)
        alone = torch.cat([model(sample) for sample in x.split(1)])
        torch.testing.assert_close(model(x), alone, rtol=1e-4, atol=1e-5)

    def test_dual_head_nano_parameter_budget(self):
        model = TwinLiteNetPlus("nano")
        self.assertLessEqual(sum(p.numel() for p in model.parameters()), 34_580)
