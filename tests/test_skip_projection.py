import unittest

import torch
from torch import nn

from twinlitenetng.model import (
    MuonSkipProjection,
    SingleLiteNetPlus,
    TwinLiteNetPlus,
)
from twinlitenetng.training import split_parameters


class SkipProjectionTests(unittest.TestCase):
    def test_dual_head_has_independent_fine_projections_and_one_shared_coarse(self) -> None:
        model = TwinLiteNetPlus("nano")
        skip = model.skip_projection
        self.assertEqual(skip.fine_tasks, ("da", "ll"))
        self.assertFalse(hasattr(skip, "fine"))
        children = dict(skip.named_children())
        self.assertEqual(set(children), {"coarse", "fine_da", "fine_ll"})

        fine_width = min(model.channels[0], 8)
        for name in ("fine_da", "fine_ll"):
            projection = children[name]
            self.assertIsInstance(projection, nn.Linear)
            self.assertEqual(projection.weight.shape, (fine_width, model.channels[1]))
            self.assertIsNone(projection.bias)
        self.assertIsNot(children["fine_da"], children["fine_ll"])
        self.assertIsNot(children["fine_da"].weight, children["fine_ll"].weight)
        self.assertNotEqual(
            children["fine_da"].weight.data_ptr(), children["fine_ll"].weight.data_ptr(),
        )
        self.assertEqual(
            skip.coarse.weight.shape, (model.channels[0], model.channels[3] + 3),
        )

        muon, _ = split_parameters(model)
        muon_ids = {id(param) for param in muon}
        for name in ("fine_da", "fine_ll", "coarse"):
            self.assertIn(id(getattr(skip, name).weight), muon_ids, name)

    def test_dual_head_routes_same_encoder_fine_to_each_task_and_shares_coarse(self) -> None:
        model = TwinLiteNetPlus("nano").eval()
        skip = model.skip_projection
        with torch.no_grad():
            skip.fine_da.weight.fill_(0.5)
            skip.fine_ll.weight.fill_(-0.25)

        image = torch.randn(1, 3, 63, 95)
        encoder_outputs = []
        coarse_outputs = []
        decoder_inputs = {}
        handles = [
            model.encoder.register_forward_hook(
                lambda _module, _args, output: encoder_outputs.append(output),
            ),
            skip.coarse.register_forward_hook(
                lambda _module, _args, output: coarse_outputs.append(output),
            ),
        ]
        for name, decoder in (("da", model.decoder_da), ("ll", model.decoder_ll)):
            handles.append(
                decoder.register_forward_pre_hook(
                    lambda _module, args, key=name: decoder_inputs.__setitem__(key, args),
                ),
            )
        try:
            with torch.inference_mode():
                da, ll = model(image)
        finally:
            for handle in handles:
                handle.remove()

        self.assertEqual(len(encoder_outputs), 1)
        _encoded, raw_fine, raw_coarse = encoder_outputs[0]
        self.assertEqual(len(coarse_outputs), 1)
        self.assertIs(decoder_inputs["da"][0], decoder_inputs["ll"][0])
        self.assertIs(decoder_inputs["da"][2], decoder_inputs["ll"][2])
        torch.testing.assert_close(
            decoder_inputs["da"][2], coarse_outputs[0].movedim(-1, 1),
        )

        with torch.inference_mode():
            expected_coarse = skip.coarse(raw_coarse.movedim(1, -1)).movedim(-1, 1)
            expected_da = skip.fine_da(raw_fine.movedim(1, -1)).movedim(-1, 1)
            expected_ll = skip.fine_ll(raw_fine.movedim(1, -1)).movedim(-1, 1)
            torch.testing.assert_close(decoder_inputs["da"][2], expected_coarse)
            torch.testing.assert_close(decoder_inputs["da"][1], expected_da)
            torch.testing.assert_close(decoder_inputs["ll"][1], expected_ll)
        self.assertFalse(torch.allclose(decoder_inputs["da"][1], decoder_inputs["ll"][1]))

        self.assertEqual(da.shape, (1, 2, 63, 95))
        self.assertEqual(ll.shape, (1, 2, 63, 95))

    def test_dual_head_fine_projections_isolate_outputs_and_gradients(self) -> None:
        torch.manual_seed(0)
        model = TwinLiteNetPlus("nano").eval()
        image = torch.randn(1, 3, 64, 96)
        skip = model.skip_projection
        with torch.no_grad():
            baseline_da, baseline_ll = model(image)
            skip.fine_ll.weight.add_(1.0)
            da_after_ll, ll_after_ll = model(image)
            skip.fine_ll.weight.sub_(1.0)
            skip.fine_da.weight.add_(1.0)
            da_after_da, ll_after_da = model(image)

        torch.testing.assert_close(da_after_ll, baseline_da, rtol=1e-5, atol=1e-5)
        self.assertFalse(torch.allclose(ll_after_ll, baseline_ll))
        torch.testing.assert_close(ll_after_da, baseline_ll, rtol=1e-5, atol=1e-5)
        self.assertFalse(torch.allclose(da_after_da, baseline_da))

        model = TwinLiteNetPlus("nano")
        skip = model.skip_projection
        da, ll = model(image)
        da.square().mean().backward()
        self.assertIsNotNone(skip.fine_da.weight.grad)
        self.assertGreater(skip.fine_da.weight.grad.abs().sum().item(), 0)
        self.assertIsNone(skip.fine_ll.weight.grad)

        model.zero_grad(set_to_none=True)
        da, ll = model(image)
        ll.square().mean().backward()
        self.assertIsNone(skip.fine_da.weight.grad)
        self.assertIsNotNone(skip.fine_ll.weight.grad)
        self.assertGreater(skip.fine_ll.weight.grad.abs().sum().item(), 0)

    def test_single_task_keeps_one_fine_projection_and_no_unused_params(self) -> None:
        for directional in (False, True):
            with self.subTest(directional=directional):
                model = SingleLiteNetPlus("nano", directional=directional)
                skip = model.skip_projection
                self.assertEqual(skip.fine_tasks, ())
                self.assertEqual(set(dict(skip.named_children())), {"fine", "coarse"})
                self.assertFalse(hasattr(skip, "fine_da"))
                self.assertFalse(hasattr(skip, "fine_ll"))
                self.assertIsInstance(skip.fine, nn.Linear)

                twin = TwinLiteNetPlus("nano")
                added = min(model.channels[0], 8) * model.channels[1]
                self.assertEqual(
                    sum(p.numel() for p in twin.skip_projection.parameters())
                    - sum(p.numel() for p in skip.parameters()),
                    added,
                )
                self.assertEqual(
                    sum(p.numel() for p in twin.encoder.parameters()),
                    sum(p.numel() for p in model.encoder.parameters()),
                )

                output = model(torch.randn(1, 3, 63, 95))
                output.square().mean().backward()
                for name, param in skip.named_parameters():
                    self.assertIsNotNone(param.grad, name)
                    self.assertTrue(torch.isfinite(param.grad).all(), name)
                    self.assertGreater(param.grad.abs().sum().item(), 0, name)

    def test_skip_projection_legacy_forward_and_task_validation(self) -> None:
        skip = MuonSkipProjection((4, 8, 16, 32, 64))
        self.assertEqual(set(dict(skip.named_children())), {"fine", "coarse"})
        fine = torch.randn(1, 8, 4, 6)
        coarse = torch.randn(1, 35, 2, 3)
        projected_fine, projected_coarse = skip(fine, coarse)
        self.assertEqual(projected_fine.shape, (1, 4, 4, 6))
        self.assertEqual(projected_coarse.shape, (1, 4, 2, 3))
        with self.assertRaises(ValueError):
            skip.project_fine(fine, "da")

        dual = MuonSkipProjection((4, 8, 16, 32, 64), fine_tasks=("da", "ll"))
        with self.assertRaises(ValueError):
            dual(fine, coarse)
        with self.assertRaises(ValueError):
            dual.project_fine(fine, "missing")
        with self.assertRaises(ValueError):
            MuonSkipProjection((4, 8, 16, 32, 64), fine_tasks=("da", "da"))
