import unittest

import torch
from torch import nn

from twinlitenetng.training import MatrixMuon


class MatrixMuonTests(unittest.TestCase):
    def test_strided_gradient_matches_native_matrix_step(self):
        kernel = nn.Parameter(torch.randn(4, 3, 3, 3))
        reference = nn.Parameter(kernel.detach().flatten(1).clone())
        optimizer = MatrixMuon([kernel])
        native = torch.optim.Muon([reference])
        for _ in range(2):
            kernel.grad = torch.randn_like(kernel, memory_format=torch.channels_last)
            reference.grad = kernel.grad.flatten(1).clone()
            optimizer.prepare_grads()
            optimizer.step()
            native.step()
            torch.testing.assert_close(kernel.flatten(1), reference)
            optimizer.zero_grad()
            self.assertIsNone(kernel.grad)
            self.assertIsNone(optimizer.param_groups[0]["params"][0].grad)
