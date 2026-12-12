import unittest

import torch
from torch import nn
from torch.nn import functional as F

from twinlitenetng.model import MuonDecoder


class MuonFusionTests(unittest.TestCase):
    def test_only_coarse_stage_uses_learned_linear_fusion(self) -> None:
        decoder = MuonDecoder((2, 2, 4, 4, 8)).eval()
        coarse, fine = decoder.coarse, decoder.fine
        self.assertEqual(set(dict(coarse.named_parameters(recurse=False))), set())
        self.assertEqual(set(dict(fine.named_parameters(recurse=False))), {"gate_scale", "gate_bias"})
        self.assertEqual(
            [name for name, layer in fine.named_children() if isinstance(layer, nn.Linear)], ["mix"],
        )
        for layer, shape in ((coarse.gate, (2, 4)), (coarse.skip_proj, (2, 2))):
            self.assertIsInstance(layer, nn.Linear)
            self.assertEqual(layer.weight.shape, shape)
            self.assertIsNone(layer.bias)

        x = torch.tensor([[[[1.0]], [[2.0]]]])
        skip = torch.arange(8, dtype=torch.float32).reshape(1, 2, 2, 2) / 4
        with torch.no_grad():
            coarse.mix.weight.copy_(torch.eye(2))
            coarse.spatial.weight.zero_()
            coarse.gate.weight.copy_(torch.tensor([[0.0, 1.0, -1.0, 0.0], [1.0, 0.0, 0.0, 1.0]]))
            coarse.skip_proj.weight.copy_(torch.tensor([[0.0, 2.0], [-1.0, 0.0]]))

            base = F.silu(coarse.norm(x.expand_as(skip)))
            d0, d1 = base.unbind(dim=1)
            s0, s1 = skip.unbind(dim=1)
            expected = base + torch.stack((
                torch.sigmoid(d1 - s0) * (2 * s1),
                torch.sigmoid(d0 + s1) * -s0,
            ), dim=1)
            torch.testing.assert_close(coarse(x, skip), expected)
