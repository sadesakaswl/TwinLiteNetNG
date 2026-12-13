import unittest

import torch
from torch import nn

from twinlitenetng.model import SingleLiteNetPlus, TwinLiteNetPlus


class LinearCAAMTests(unittest.TestCase):
    def setUp(self) -> None:
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)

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
                    (nn.Linear, nn.LayerNorm, nn.SiLU),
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
