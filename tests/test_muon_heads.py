import unittest

import torch
from torch import nn

from twinlitenetng.engine import create_model
from twinlitenetng.model import SingleLiteNetPlus, UpConvBlock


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

    def test_classifier_and_hidden_mixers_use_different_optimizers(self) -> None:
        device = torch.device("cpu")
        for task in ("DA", "LL", "both"):
            with self.subTest(task=task):
                model = create_model("muon-nano", task, device)
                # Match train's rank-based optimizer split.
                muon = torch.optim.Muon(p for p in model.parameters() if p.ndim == 2)
                adamw = torch.optim.AdamW(p for p in model.parameters() if p.ndim != 2)
                muon_ids = {id(p) for group in muon.param_groups for p in group["params"]}
                adamw_ids = {id(p) for group in adamw.param_groups for p in group["params"]}
                heads = (model.decoder_da, model.decoder_ll) if task == "both" else (model.decoder,)
                for head in heads:
                    self.assertIsInstance(head.classifier, nn.Conv2d)
                    self.assertEqual(head.classifier.kernel_size, (1, 1))
                    for param in head.classifier.parameters():
                        self.assertIn(id(param), adamw_ids)
                        self.assertNotIn(id(param), muon_ids)
                    for mixer in (head.coarse.mix, head.fine.mix):
                        self.assertIn(id(mixer.weight), muon_ids)
                        self.assertNotIn(id(mixer.weight), adamw_ids)
