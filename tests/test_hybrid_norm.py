import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from twinlitenetng.engine import load_model
from twinlitenetng.model import PixelRMSNorm, SingleLiteNetPlus, TwinLiteNetPlus
from twinlitenetng.training import split_parameters


class HybridNormTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_muon_normalization_and_optimizer_assignment(self):
        for size in ("nano", "small", "medium", "large"):
            with self.subTest(size=size):
                model = TwinLiteNetPlus(f"muon-{size}")
                self.assertIsInstance(model.encoder.level1.bn, PixelRMSNorm)
                self.assertIsInstance(model.caam.conv_out[1], PixelRMSNorm)
                self.assertFalse(any(isinstance(m, nn.BatchNorm2d) for m in model.modules()))
                adamw = set(split_parameters(model)[1])
                for decoder in (model.decoder_da, model.decoder_ll):
                    for block in (decoder.fine, decoder.coarse):
                        self.assertIsInstance(block.norm, nn.GroupNorm)
                        self.assertLessEqual(block.norm.num_groups, 8)
                for module in model.modules():
                    if isinstance(module, (nn.RMSNorm, nn.GroupNorm, nn.LayerNorm)):
                        self.assertTrue(set(module.parameters()) <= adamw)
        self.assertIsInstance(TwinLiteNetPlus("nano").encoder.level1.bn, nn.BatchNorm2d)

    @torch.no_grad()
    def test_training_output_is_independent_of_batch_companions(self):
        # Nano has no stochastic depth; use train mode to catch accidental BatchNorm.
        model = SingleLiteNetPlus("muon-nano", directional=True).train()
        x = torch.randn(2, 3, 64, 96)
        together = model(x)
        alone = torch.cat([model(sample) for sample in x.split(1)])
        torch.testing.assert_close(together, alone, rtol=1e-4, atol=1e-5)

    @torch.no_grad()
    def test_legacy_batchnorm_inference_and_fusion(self):
        model = TwinLiteNetPlus("muon-nano", legacy_batchnorm=True).eval()
        model.encoder.level1.bn.running_mean.uniform_(-0.2, 0.2)
        x = torch.randn(1, 3, 64, 96)
        expected = model(x)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.pth"
            torch.save(model.state_dict(), path)
            for fuse in (False, True):
                restored = load_model("muon-nano", "both", path, torch.device("cpu"), False, fuse=fuse)
                torch.testing.assert_close(restored(x), expected, rtol=1e-4, atol=1e-5)
