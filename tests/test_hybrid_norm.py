import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from twinlitenetng.engine import load_model
from twinlitenetng.model import PixelRMSNorm, SingleLiteNetPlus, SpatialLinear, TwinLiteNetPlus
from twinlitenetng.training import split_parameters


class HybridNormTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_pre_muon_decoders_fail_with_migration_message(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "old.pth"
            for task, decoder in (("DA", "up_1"), ("both", "up_1_da")):
                with self.subTest(task=task):
                    torch.save({"state_dict": {f"{decoder}.conv.weight": torch.ones(1)}}, path)
                    with self.assertRaisesRegex(ValueError, "Pre-Muon checkpoints"):
                        load_model("nano", task, path, torch.device("cpu"), False)

    def test_muon_normalization_and_optimizer_assignment(self):
        for size in ("nano", "small", "medium", "large"):
            with self.subTest(size=size):
                model = TwinLiteNetPlus(size)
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

    @torch.no_grad()
    def test_training_output_is_independent_of_batch_companions(self):
        # Nano has no stochastic depth; use train mode to catch accidental BatchNorm.
        model = SingleLiteNetPlus(directional=True).train()
        x = torch.randn(2, 3, 64, 96)
        together = model(x)
        alone = torch.cat([model(sample) for sample in x.split(1)])
        torch.testing.assert_close(together, alone, rtol=1e-4, atol=1e-5)

    @torch.no_grad()
    def test_legacy_batchnorm_inference_and_fusion(self):
        model = TwinLiteNetPlus("nano", legacy_batchnorm=True).eval()
        foldable = ("encoder.level1.bn", "encoder.b1.norm", "decoder_ll.fine.norm")
        for name in (*foldable, "caam.conv_out.1"):
            norm = model.get_submodule(name)
            self.assertIsInstance(norm, nn.BatchNorm2d)
            norm.running_mean.fill_(0.2)
            norm.running_var.fill_(1.5)
            norm.weight.fill_(0.8)
            norm.bias.fill_(-0.1)
        x = torch.randn(1, 3, 64, 96)
        expected = model(x)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "legacy.pth"
            torch.save(model.state_dict(), path)
            for fuse in (False, True):
                with self.subTest(fuse=fuse):
                    restored = load_model("nano", "both", path, torch.device("cpu"), False, fuse=fuse)
                    self.assertIsInstance(restored.encoder.b1, SpatialLinear)
                    self.assertIsInstance(restored.caam.conv_cam, nn.Linear)
                    for name in foldable:
                        norm_type = nn.Identity if fuse else nn.BatchNorm2d
                        self.assertIsInstance(restored.get_submodule(name), norm_type, name)
                    if not fuse:
                        torch.testing.assert_close(restored.state_dict(), model.state_dict())
                    torch.testing.assert_close(restored(x), expected, rtol=1e-4, atol=1e-5)
