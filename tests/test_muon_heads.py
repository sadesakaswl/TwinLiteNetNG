import unittest

import torch
from torch import nn

from twinlitenetng.engine import create_model
from twinlitenetng.model import SingleLiteNetPlus, TwinLiteNetPlus, UpConvBlock
from twinlitenetng.training import split_parameters


class MuonHeadTests(unittest.TestCase):
    def test_single_head_routing(self) -> None:
        device = torch.device("cpu")
        twin = create_model("muon-nano", "both", device)
        default = SingleLiteNetPlus("muon-nano")
        self.assertEqual(default.decoder.fine.spatial.kernel_size, (3, 3))
        for task, twin_head, kernel in (
            ("DA", twin.decoder_da, (3, 3)),
            ("LL", twin.decoder_ll, (5, 1)),
        ):
            with self.subTest(task=task):
                single = create_model("muon-nano", task, device)
                self.assertEqual(single.decoder.fine.spatial.kernel_size, kernel)
                self.assertEqual(twin_head.fine.spatial.kernel_size, kernel)
                self.assertIsInstance(create_model("nano", task, device).out, UpConvBlock)

    def test_muon_parameter_routing(self) -> None:
        device = torch.device("cpu")
        for task in ("DA", "LL", "both"):
            with self.subTest(task=task):
                model = create_model("muon-nano", task, device)
                muon_params, adamw_params = split_parameters(model)
                self.assertIsInstance(muon_params, list)
                self.assertIsInstance(adamw_params, list)
                muon_ids = {id(p) for p in muon_params}
                adamw_ids = {id(p) for p in adamw_params}
                self.assertEqual(len(muon_ids), len(muon_params))
                self.assertEqual(len(adamw_ids), len(adamw_params))
                self.assertFalse(muon_ids & adamw_ids)
                for name, param in model.named_parameters():
                    expected_ids = muon_ids if param.ndim >= 2 or name.endswith(".gate_scale") else adamw_ids
                    self.assertIn(id(param), expected_ids, name)
                self.assertEqual(muon_ids | adamw_ids, {id(p) for p in model.parameters()})

                heads = (model.decoder_da, model.decoder_ll) if task == "both" else (model.decoder,)
                for head in heads:
                    self.assertIsInstance(head.classifier, nn.Linear)
                    self.assertEqual(head.classifier.out_features, 2)

    def test_load_legacy_convolution_classifier_weights(self) -> None:
        model = TwinLiteNetPlus("muon-nano")
        legacy = model.state_dict()
        for head in ("decoder_da", "decoder_ll"):
            key = f"{head}.classifier.weight"
            legacy[key] = legacy[key][:, :, None, None].clone()

        restored = TwinLiteNetPlus("muon-nano")
        restored.load_state_dict(legacy, strict=True)
        torch.testing.assert_close(restored.state_dict(), model.state_dict())
