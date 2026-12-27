import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from twinlitenetng.engine import create_model, load_model
from twinlitenetng.model import (
    Encoder,
    GroupRMSNorm,
    Downsample,
    PixelRMSNorm,
    SingleLiteNetPlus,
    SpatialChannelMixer,
    SpatialLinear,
    TwinLiteNetPlus,
)
from twinlitenetng.settings import MODEL_CONFIGS


class EncoderTests(unittest.TestCase):
    def test_all_sizes_use_encoder_downsamplers_and_fusions(self) -> None:
        for config in MODEL_CONFIGS:
            with self.subTest(config=config):
                encoder = Encoder(config)
                conv, norm, act = encoder.b1
                self.assertIsInstance(conv, nn.Conv2d)
                self.assertEqual(conv.kernel_size, (3, 3))
                self.assertEqual(conv.stride, (1, 1))
                self.assertEqual(conv.padding, (1, 1))
                self.assertEqual(conv.groups, 1)
                self.assertIsNone(conv.bias)
                self.assertIsInstance(norm, PixelRMSNorm)
                self.assertIsInstance(act, nn.SiLU)
                fusions = (encoder.b2, encoder.b3)
                downsamplers = (encoder.level2_0, encoder.level3_0)
                for block in fusions:
                    self.assertIsInstance(block, SpatialLinear)
                    self.assertIsInstance(block.mix, nn.Linear)
                    self.assertIsInstance(block.act, nn.SiLU)
                    self.assert_depthwise(block.spatial, (3, 3), (1, 1), (1, 1))
                for block in downsamplers:
                    self.assertIsInstance(block, Downsample)
                    self.assertEqual(block.conv.kernel_size, (3, 3))
                    self.assertEqual(block.conv.stride, (2, 2))
                    self.assertEqual(block.conv.padding, (1, 1))
                    self.assertEqual(block.conv.groups, 1)
                    self.assertIsNone(block.conv.bias)
                    self.assertIsInstance(block.bn, PixelRMSNorm)
                    self.assertIsInstance(block.act, nn.SiLU)
                for stage, rates in ((encoder.level2, (1, 2, 4)), (encoder.level3, (1, 4, 8))):
                    for block in stage:
                        self.assertIsInstance(block, SpatialChannelMixer)
                        self.assertIsInstance(block.spatial.branches[0], nn.Identity)
                        for conv, d in zip(block.spatial.branches[1:], rates, strict=True):
                            self.assert_depthwise(conv, (3, 3), (1, 1), (d, d), dilation=d)
                    self.assertTrue(all(block.eca is None for block in stage[:-1]))
                    self.assertIsInstance(stage[-1].eca, nn.Conv1d)

    def assert_depthwise(self, conv, kernel_size, stride, padding, dilation=1) -> None:
        self.assertIsInstance(conv, nn.Conv2d)
        self.assertEqual(conv.kernel_size, kernel_size)
        self.assertEqual(conv.stride, stride)
        self.assertEqual(conv.padding, padding)
        self.assertEqual(conv.dilation, (dilation, dilation))
        self.assertEqual(conv.groups, conv.in_channels)
        self.assertEqual(conv.out_channels, conv.in_channels)
        self.assertIsNone(conv.bias)

    def test_downsample_rounds_odd_dimensions_up(self) -> None:
        block = Downsample(8, 16).eval()
        with torch.inference_mode():
            for height, width in ((11, 17), (12, 16), (11, 16), (12, 17)):
                with self.subTest(height=height, width=width):
                    h, w = (height + 1) // 2, (width + 1) // 2
                    output = block(torch.randn(1, 8, height, width))
                    self.assertEqual(output.shape, (1, 16, h, w))

    def test_spatial_mixer_accumulates_dilated_branches_without_identity(self) -> None:
        spatial = SpatialChannelMixer(9).spatial
        identity, dilation1, dilation2, dilation4 = spatial.branches
        self.assertIsInstance(identity, nn.Identity)
        self.assert_depthwise(dilation1, (3, 3), (1, 1), (1, 1), dilation=1)
        self.assert_depthwise(dilation2, (3, 3), (1, 1), (2, 2), dilation=2)
        self.assert_depthwise(dilation4, (3, 3), (1, 1), (4, 4), dilation=4)

        x = torch.zeros(1, 9, 9, 9)
        impulse = torch.arange(1, 10, dtype=x.dtype)
        x[0, :, 4, 4] = impulse
        expected = x.clone()
        expected[0, 3:5, 3:6, 3:6] = impulse[3:5, None, None]
        expected[0, 5:7, 2:7:2, 2:7:2] = impulse[5:7, None, None]
        expected[0, 7:, ::4, ::4] = impulse[7:, None, None]
        expected[:, 5:7] += expected[:, 3:5]
        expected[:, 7:] += expected[:, 5:7]
        with torch.no_grad():
            for conv in (dilation1, dilation2, dilation4):
                conv.weight.fill_(1)
            torch.testing.assert_close(spatial(x), expected)

    def test_split_spatial_mixer_preserves_shapes_and_branch_config(self) -> None:
        for channels in (4, 9, 10, 16):
            with self.subTest(channels=channels):
                mixer = SpatialChannelMixer(channels).spatial
                width = channels // 4
                self.assertEqual(mixer.split_sizes, (channels - 3 * width, width, width, width))
                for dilation, conv in zip((1, 2, 4), mixer.branches[1:], strict=True):
                    self.assert_depthwise(conv, (3, 3), (1, 1), (dilation, dilation), dilation)
                    self.assertEqual(conv.in_channels, width)
                    self.assertEqual(conv.groups, width)
                output = mixer(torch.randn(2, channels, 5, 7))
                self.assertEqual(output.shape, (2, channels, 5, 7))

    def test_mixer_gates_and_scales_the_residual_before_drop_path(self) -> None:
        channels = 8
        block = SpatialChannelMixer(channels, use_eca=True, drop_path=1.0)
        norm, swiglu = block.mlp
        self.assertIsInstance(norm, nn.RMSNorm)
        self.assertEqual(norm.eps, 1e-6)
        linears = [module for module in swiglu.modules() if isinstance(module, nn.Linear)]
        self.assertEqual(len(linears), 3)
        self.assertTrue(all(layer.bias is None for layer in linears))
        self.assertEqual([layer.weight.shape for layer in linears], [(8, 8), (8, 8), (8, 8)])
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

    def test_swiglu_default_hidden_width_is_input_width(self) -> None:
        for channels in (4, 8, 16, 32):
            with self.subTest(channels=channels):
                swiglu = SpatialChannelMixer(channels).mlp[1]
                self.assertEqual(swiglu.gate.weight.shape, (channels, channels))
                self.assertEqual(swiglu.value.weight.shape, (channels, channels))
                self.assertEqual(swiglu.proj.weight.shape, (channels, channels))
                x = torch.randn(2, 3, 5, channels)
                output = swiglu(x)
                expected = swiglu.proj(
                    nn.functional.silu(swiglu.gate(x)) * swiglu.value(x)
                )
                torch.testing.assert_close(output, expected)
                self.assertEqual(output.shape, x.shape)

    def test_dual_head_nano_parameter_budget(self) -> None:
        model = TwinLiteNetPlus("nano")
        total = sum(param.numel() for param in model.parameters())
        self.assertLessEqual(total, 34_580)

    def test_learned_skip_and_both_head_shapes(self) -> None:
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)

        model = TwinLiteNetPlus("nano").eval()
        image = torch.randn(1, 3, 63, 95)
        with torch.inference_mode():
            encoded, fine, coarse = model.encoder(image)
            da, ll = model(image)

        self.assertEqual(encoded.shape, (1, 16, 8, 12))
        self.assertEqual(fine.shape, (1, 8, 32, 48))
        self.assertEqual(coarse.shape, (1, 35, 16, 24))
        self.assertEqual(da.shape, (1, 2, 63, 95))
        self.assertEqual(ll.shape, da.shape)


class HybridNormTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_load_model_rejects_old_decoder_weights(self):
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old_decoder.pth"
            for task, decoder in (("DA", "up_1"), ("both", "up_1_da"), ("both", "up_1_ll")):
                key = f"{decoder}.conv.weight"
                with self.subTest(task=task, key=key):
                    weights = create_model("nano", task, device).state_dict()
                    weights[key] = torch.ones(1)
                    torch.save({"state_dict": weights}, path)
                    with self.assertRaises(RuntimeError) as error:
                        load_model("nano", task, path, device, False)
                    self.assertIn(f'Unexpected key(s) in state_dict: "{key}"', str(error.exception))

    def test_group_rms_norm_reduces_channels_and_space_without_centering(self):
        norm = GroupRMSNorm(2, 4)
        x = torch.arange(1, 33, dtype=torch.float32).reshape(2, 4, 2, 2)
        expected = torch.cat([
            group / (group.square().mean((1, 2, 3), keepdim=True) + norm.eps).sqrt()
            for group in x.chunk(2, dim=1)
        ], dim=1)
        torch.testing.assert_close(norm(x), expected)
        large = (x * 1000).half()
        torch.testing.assert_close(norm.half()(large), norm.float()(large.float()).half())

    def test_encoder_and_decoder_normalization(self):
        for size in ("nano", "small", "medium", "large"):
            with self.subTest(size=size):
                model = TwinLiteNetPlus(size)
                self.assertIsInstance(model.encoder.level1.bn, PixelRMSNorm)
                self.assertIsInstance(model.caam.conv_out[1], PixelRMSNorm)
                self.assertFalse(any(isinstance(m, nn.BatchNorm2d) for m in model.modules()))
                for decoder in (model.decoder_da, model.decoder_ll):
                    for block in (decoder.fine, decoder.coarse):
                        self.assertIsInstance(block.norm, GroupRMSNorm)
                        self.assertEqual(block.norm.num_groups, 2)

    @torch.no_grad()
    def test_training_output_is_independent_of_batch_companions(self):
        # Nano has no stochastic depth; use train mode to catch accidental BatchNorm.
        model = SingleLiteNetPlus(directional=True).train()
        x = torch.randn(2, 3, 64, 96)
        together = model(x)
        alone = torch.cat([model(sample) for sample in x.split(1)])
        torch.testing.assert_close(together, alone, rtol=1e-4, atol=1e-5)

    def test_load_model_rejects_batchnorm_running_stats(self):
        weights = TwinLiteNetPlus("nano").state_dict()
        scale = weights["encoder.level1.bn.weight"]
        weights["encoder.level1.bn.running_mean"] = torch.zeros_like(scale)
        weights["encoder.level1.bn.running_var"] = torch.ones_like(scale)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batchnorm.pth"
            torch.save(weights, path)
            with self.assertRaises(RuntimeError) as error:
                load_model("nano", "both", path, torch.device("cpu"), False)
            self.assertIn(
                'Unexpected key(s) in state_dict: "encoder.level1.bn.running_mean", '
                '"encoder.level1.bn.running_var"',
                str(error.exception),
            )
