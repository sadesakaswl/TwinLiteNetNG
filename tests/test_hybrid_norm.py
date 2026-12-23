import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn

from twinlitenetng.engine import create_model, load_model
from twinlitenetng.model import GroupRMSNorm, PixelRMSNorm, SingleLiteNetPlus, TwinLiteNetPlus
from twinlitenetng.training import split_parameters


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
                        self.assertIsInstance(block.norm, GroupRMSNorm)
                        self.assertEqual(block.norm.num_groups, 2)
                for module in model.modules():
                    if isinstance(module, (nn.RMSNorm, GroupRMSNorm, nn.LayerNorm)):
                        self.assertTrue(set(module.parameters()) <= adamw)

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
