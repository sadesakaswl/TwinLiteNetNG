import unittest

import torch
from torch import nn

from twinlitenetng.model import ConvBatchnormRelu, Encoder, SpatialLinear, StrideESP, TwinLiteNetPlus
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
                        self.assertEqual(block.spatial.stride, (1, 1))
                for block in (encoder.level2_0, encoder.level3_0):
                    self.assertIsInstance(block, SpatialLinear if muon else StrideESP)
                    if muon:
                        self.assertEqual(block.spatial.stride, (2, 2))
                if muon:
                    for block in (encoder.b1, encoder.b2, encoder.b3, encoder.level2_0, encoder.level3_0):
                        self.assertEqual(block.spatial.groups, block.spatial.in_channels)
                        self.assertEqual(block.spatial.out_channels, block.spatial.in_channels)
                        self.assertIsInstance(block.mix, nn.Linear)
                        self.assertIsInstance(block.act, nn.SiLU)
                    for stage in (encoder.level2, encoder.level3):
                        self.assertTrue(all(block.eca is None for block in stage[:-1]))
                        self.assertIsInstance(stage[-1].eca, nn.Conv1d)

    def test_spatial_linear_downsamples_before_per_pixel_mixing(self) -> None:
        block = SpatialLinear(8, 16, stride=2).eval()
        mix_inputs = []
        with torch.inference_mode(), block.mix.register_forward_pre_hook(
            lambda _module, args: mix_inputs.append(args[0].shape)
        ):
            output = block(torch.randn(1, 8, 11, 17))

        self.assertEqual(mix_inputs, [(1, 6, 9, 8)])
        self.assertEqual(output.shape, (1, 16, 6, 9))

    def test_dual_head_muon_nano_parameter_budget(self) -> None:
        model = TwinLiteNetPlus("muon-nano")
        total = sum(param.numel() for param in model.parameters())
        # Match the training optimizer split: only rank-two parameters use Muon.
        muon = sum(param.numel() for param in model.parameters() if param.ndim == 2)
        self.assertLessEqual(total, 34_580)
        self.assertGreaterEqual(muon / total, 0.4)
        self.assertLessEqual(muon / total, 0.6)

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
