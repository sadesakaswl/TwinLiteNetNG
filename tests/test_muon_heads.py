import unittest

import torch
from torch import nn

from twinlitenetng.engine import create_model
from twinlitenetng.model import SingleLiteNetPlus
from twinlitenetng.training import split_parameters


class MuonHeadTests(unittest.TestCase):
    def test_single_head_routing(self) -> None:
        device = torch.device("cpu")
        twin = create_model("nano", "both", device)
        default = SingleLiteNetPlus()
        self.assertEqual(default.decoder.fine.spatial.kernel_size, (3, 3))
        for task, twin_head, kernel in (
            ("DA", twin.decoder_da, (3, 3)),
            ("LL", twin.decoder_ll, (5, 3)),
        ):
            with self.subTest(task=task):
                single = create_model("nano", task, device)
                self.assertEqual(single.decoder.fine.spatial.kernel_size, kernel)
                self.assertEqual(twin_head.fine.spatial.kernel_size, kernel)

    def test_muon_parameter_routing(self) -> None:
        device = torch.device("cpu")
        for task in ("DA", "LL", "both"):
            with self.subTest(task=task):
                model = create_model("nano", task, device)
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
                    self.assertEqual(head.classifier.out_features, 8 if head.directional else 2)
                    if head.directional:
                        self.assertIsInstance(head.pixel_shuffle, nn.PixelShuffle)
                        self.assertEqual(head.pixel_shuffle.upscale_factor, 2)
                    else:
                        self.assertFalse(hasattr(head, "pixel_shuffle"))

    def test_strict_load_rejects_convolution_classifier_weights(self) -> None:
        device = torch.device("cpu")
        for task, head in (("DA", "decoder"), ("both", "decoder_da"), ("both", "decoder_ll")):
            key = f"{head}.classifier.weight"
            with self.subTest(task=task, key=key):
                model = create_model("nano", task, device)
                weights = model.state_dict()
                weights[key] = weights[key][:, :, None, None]
                with self.assertRaises(RuntimeError) as error:
                    model.load_state_dict(weights, strict=True)
                self.assertIn(f"size mismatch for {key}:", str(error.exception))
