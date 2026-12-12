import unittest

import torch
from torch import nn

from twinlitenetng.model import (
    ConvBatchnormRelu,
    DepthwiseESP,
    Encoder,
    SpatialChannelMixer,
    SpatialLinear,
    StrideESP,
    TwinLiteNetPlus,
)
from twinlitenetng.model_config import MODEL_CONFIGS


class MuonEncoderTests(unittest.TestCase):
    def test_only_muon_variants_replace_encoder_downsamplers_and_fusions(self) -> None:
        for config in MODEL_CONFIGS:
            with self.subTest(config=config):
                encoder = Encoder(config)
                muon = config.startswith("muon-")
                for block in (encoder.b1, encoder.b2, encoder.b3):
                    self.assertIsInstance(block, SpatialLinear if muon else ConvBatchnormRelu)
                    if muon:
                        self.assert_depthwise(block.spatial, (3, 3), (1, 1), (1, 1))
                for block in (encoder.level2_0, encoder.level3_0):
                    self.assertIsInstance(block, SpatialLinear if muon else StrideESP)
                    if muon:
                        vertical, horizontal = block.spatial
                        self.assert_depthwise(vertical, (7, 1), (2, 1), (3, 0))
                        self.assert_depthwise(horizontal, (1, 7), (1, 2), (0, 3))
                for stage in (encoder.level2, encoder.level3):
                    for block in stage:
                        self.assertIsInstance(block, SpatialChannelMixer if muon else DepthwiseESP)
                    if muon:
                        self.assertTrue(all(block.eca is None for block in stage[:-1]))
                        self.assertIsInstance(stage[-1].eca, nn.Conv1d)
                if muon:
                    for block in (encoder.b1, encoder.b2, encoder.b3, encoder.level2_0, encoder.level3_0):
                        self.assertIsInstance(block.mix, nn.Linear)
                        self.assertIsInstance(block.act, nn.SiLU)

    def assert_depthwise(self, conv, kernel_size, stride, padding) -> None:
        self.assertIsInstance(conv, nn.Conv2d)
        self.assertEqual(conv.kernel_size, kernel_size)
        self.assertEqual(conv.stride, stride)
        self.assertEqual(conv.padding, padding)
        self.assertEqual(conv.groups, conv.in_channels)
        self.assertEqual(conv.out_channels, conv.in_channels)
        self.assertIsNone(conv.bias)

    def test_spatial_linear_downsamples_before_per_pixel_mixing(self) -> None:
        block = SpatialLinear(8, 16, stride=2).eval()
        mix_inputs = []
        with torch.inference_mode(), block.mix.register_forward_pre_hook(
            lambda _module, args: mix_inputs.append(args[0].shape)
        ):
            for height, width in ((11, 17), (12, 16), (11, 16), (12, 17)):
                with self.subTest(height=height, width=width):
                    h, w = (height + 1) // 2, (width + 1) // 2
                    output = block(torch.randn(1, 8, height, width))
                    self.assertEqual(mix_inputs.pop(), (1, h, w, 8))
                    self.assertEqual(output.shape, (1, 16, h, w))

    def test_spatial_mixer_filters_separate_channel_splits(self) -> None:
        spatial = SpatialChannelMixer(9).spatial
        identity, square, horizontal, vertical = spatial.branches
        self.assertIsInstance(identity, nn.Identity)
        self.assert_depthwise(square, (3, 3), (1, 1), (1, 1))
        self.assert_depthwise(horizontal, (1, 7), (1, 1), (0, 3))
        self.assert_depthwise(vertical, (7, 1), (1, 1), (3, 0))

        x = torch.zeros(1, 9, 7, 7)
        impulse = torch.arange(1, 10, dtype=x.dtype)
        x[0, :, 3, 3] = impulse
        expected = x.clone()
        expected[0, 3:5, 2:5, 2:5] = impulse[3:5, None, None]
        expected[0, 5:7, 3, :] = impulse[5:7, None]
        expected[0, 7:, :, 3] = impulse[7:, None]
        with torch.no_grad():
            for conv in (square, horizontal, vertical):
                conv.weight.fill_(1)
            torch.testing.assert_close(spatial(x), expected)

    def test_mixer_gates_and_scales_the_residual_before_drop_path(self) -> None:
        channels = 8
        block = SpatialChannelMixer(channels, use_eca=True, drop_path=1.0)
        norm, swiglu = block.mlp
        self.assertIsInstance(norm, nn.RMSNorm)
        self.assertEqual(norm.eps, 1e-6)
        linears = [module for module in swiglu.modules() if isinstance(module, nn.Linear)]
        self.assertEqual(len(linears), 3)
        self.assertTrue(all(layer.bias is None for layer in linears))
        self.assertEqual([layer.weight.shape for layer in linears], [(11, 8), (11, 8), (8, 11)])
        self.assertIsInstance(block.layer_scale, nn.Parameter)
        torch.testing.assert_close(block.layer_scale, torch.full((channels,), 0.1))

        x = torch.randn(2, channels, 3, 5)
        with torch.no_grad():
            torch.testing.assert_close(block(x), x, rtol=0, atol=0)
            block.eval()
            block.layer_scale.copy_(torch.linspace(0.1, 0.3, channels))
            features = norm(block.spatial(x).movedim(1, -1))
            gated = nn.functional.silu(swiglu.gate(features)) * swiglu.value(features)
            residual = swiglu.proj(gated).movedim(-1, 1)
            gate = block.eca(residual.mean(dim=(2, 3)).unsqueeze(1)).sigmoid().squeeze(1)
            expected = x + residual * gate[:, :, None, None] * block.layer_scale[None, :, None, None]
        output = block(x)
        torch.testing.assert_close(output, expected)
        output.square().mean().backward()
        for param in (block.layer_scale, *(layer.weight for layer in linears)):
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertTrue(param.grad.abs().sum() > 0)

    def test_dual_head_muon_nano_parameter_budget(self) -> None:
        model = TwinLiteNetPlus("muon-nano")
        total = sum(param.numel() for param in model.parameters())
        # Match the training optimizer split: only rank-two parameters use Muon.
        muon = sum(param.numel() for param in model.parameters() if param.ndim == 2)
        self.assertLessEqual(total, 34_580)
        self.assertGreaterEqual(muon / total, 0.4)

    def test_learned_skip_and_both_head_shapes(self) -> None:
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)

        model = TwinLiteNetPlus("muon-nano").eval()
        image = torch.randn(1, 3, 63, 95)
        with torch.inference_mode():
            encoded, fine, coarse = model.encoder(image, learned_skips=True)
            da, ll = model(image)

        self.assertEqual(encoded.shape, (1, 16, 8, 12))
        self.assertEqual(fine.shape, (1, 8, 32, 48))
        self.assertEqual(coarse.shape, (1, 35, 16, 24))
        self.assertEqual(da.shape, (1, 2, 63, 95))
        self.assertEqual(ll.shape, da.shape)
