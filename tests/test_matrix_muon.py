import unittest

import torch
from torch import nn

from twinlitenetng.model import TwinLiteNetPlus
from twinlitenetng.training import MatrixMuon, migrate_optimizer_states, split_parameters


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

    def test_old_optimizer_state_follows_parameter_not_index(self):
        model = TwinLiteNetPlus("muon-nano")
        weights = model.state_dict()
        groups = {"muon": [], "adamw": []}
        names = {}
        for name, param in model.named_parameters():
            names[param] = name
            if name.endswith("classifier.weight"):
                weights[name] = weights[name][:, :, None, None]
            groups["muon" if weights[name].ndim == 2 else "adamw"].append(name)
        saved = {k: {"param_groups": [{"params": list(range(len(v)))}], "state": dict(enumerate(v))}
                 for k, v in groups.items()}
        new = split_parameters(model)
        migrate_optimizer_states({"state_dict": weights, "optimizers": saved}, model, *new)
        for key, params in zip(("muon", "adamw"), new, strict=True):
            self.assertEqual(saved[key]["param_groups"][0]["params"], list(range(len(params))))
            for i, param in enumerate(params):
                name = names[param]
                self.assertEqual(saved[key]["state"].get(i), name if name in groups[key] else None)
