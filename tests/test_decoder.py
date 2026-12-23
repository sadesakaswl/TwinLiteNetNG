import unittest

import torch
from torch import nn
from torch.nn import functional as F

from twinlitenetng.engine import create_model
from twinlitenetng.model import GroupRMSNorm, MuonDecoder, MuonSkipProjection, SingleLiteNetPlus, TwinLiteNetPlus
from twinlitenetng.training import split_parameters


class MuonDecoderTests(unittest.TestCase):
    def test_lane_refinement_kernel_padding_groups_and_horizontal_response(self) -> None:
        decoder = MuonDecoder((2, 2, 4, 4, 8), directional=True).eval()
        fine = decoder.fine
        spatial = fine.spatial
        self.assertEqual(spatial.kernel_size, (5, 3))
        self.assertEqual(spatial.padding, (2, 1))
        self.assertEqual(spatial.groups, 2)
        self.assertIsNone(spatial.bias)
        self.assertIsInstance(fine.norm, GroupRMSNorm)
        self.assertEqual(fine.norm.num_groups, 2)
        self.assertEqual(fine.norm.num_channels, 2)

        drivable = MuonDecoder((2, 2, 4, 4, 8), directional=False).eval().fine.spatial
        self.assertEqual(drivable.kernel_size, (3, 3))
        self.assertEqual(drivable.padding, (1, 1))
        self.assertEqual(drivable.groups, 2)
        self.assertIsNone(drivable.bias)

        x = torch.arange(48, dtype=torch.float32).reshape(1, 2, 4, 6)
        with torch.no_grad():
            spatial.weight.zero_()
            spatial.weight[0, 0, 2, 2] = 1.0
            y = spatial(x)
        self.assertEqual(y.shape, x.shape)
        torch.testing.assert_close(y[0, 0, 1:3, 1:5], x[0, 0, 1:3, 2:6])
        torch.testing.assert_close(y[0, 1], torch.zeros_like(y[0, 1]))

    def test_lane_decoder_pixel_shuffle_ordering_and_odd_crop(self) -> None:
        decoder = MuonDecoder((2, 2, 4, 4, 8), directional=True).eval()
        self.assertIsInstance(decoder.pixel_shuffle, nn.PixelShuffle)
        self.assertEqual(decoder.pixel_shuffle.upscale_factor, 2)
        self.assertEqual(decoder.classifier.out_features, 2 * 4)

        x = torch.randn(1, 2, 2, 3)
        coarse = torch.randn(1, 2, 2, 3)
        fine = torch.randn(1, 2, 4, 5)
        with torch.no_grad():
            decoder.classifier.weight.zero_()
            decoder.classifier.bias.copy_(torch.arange(8, dtype=torch.float32))
            for size in ((8, 10), (7, 9)):
                with self.subTest(size=size):
                    output = decoder(x, fine, coarse, size)
                    self.assertEqual(output.shape, (1, 2, *size))
                    pattern = torch.tensor([[0.0, 1.0], [2.0, 3.0]]).repeat(
                        (size[0] + 1) // 2, (size[1] + 1) // 2,
                    )[:size[0], :size[1]]
                    expected = torch.stack((pattern, pattern + 4))
                    torch.testing.assert_close(output[0], expected)

    def test_lane_decoder_matches_linear_pixel_shuffle_not_bilinear(self) -> None:
        decoder = MuonDecoder((2, 2, 4, 4, 8), directional=True).eval()
        x = torch.randn(1, 2, 2, 3)
        coarse = torch.randn(1, 2, 2, 3)
        fine = torch.randn(1, 2, 4, 5)
        captured = []
        handle = decoder.classifier.register_forward_hook(
            lambda _module, _args, output: captured.append(output),
        )
        self.addCleanup(handle.remove)
        with torch.no_grad():
            for size in ((8, 10), (7, 9)):
                with self.subTest(size=size):
                    output = decoder(x, fine, coarse, size)
                    subpixel = captured.pop().movedim(-1, 1)
                    expected = F.pixel_shuffle(subpixel, 2)[..., :size[0], :size[1]]
                    torch.testing.assert_close(output, expected)

    def test_drivable_decoder_path_remains_bilinear(self) -> None:
        decoder = MuonDecoder((2, 2, 4, 4, 8), directional=False).eval()
        self.assertEqual(decoder.classifier.out_features, 2)
        self.assertFalse(any(isinstance(module, nn.PixelShuffle) for module in decoder.modules()))

        x = torch.randn(1, 2, 2, 3)
        coarse = torch.randn(1, 2, 2, 3)
        fine = torch.randn(1, 2, 4, 5)
        captured = []
        handle = decoder.classifier.register_forward_hook(
            lambda _module, _args, output: captured.append(output),
        )
        self.addCleanup(handle.remove)
        with torch.no_grad():
            for size in ((8, 10), (7, 9)):
                with self.subTest(size=size):
                    output = decoder(x, fine, coarse, size)
                    logits = captured.pop().movedim(-1, 1)
                    expected = F.interpolate(logits, size=size, mode="bilinear", align_corners=False)
                    torch.testing.assert_close(output, expected)

    def test_full_model_output_shapes_for_odd_and_even_inputs(self) -> None:
        cases = (
            ("single-da", lambda: SingleLiteNetPlus("nano"), 1),
            ("single-ll", lambda: SingleLiteNetPlus("nano", directional=True), 1),
            ("twin", lambda: TwinLiteNetPlus("nano"), 2),
        )
        for name, make_model, head_count in cases:
            model = make_model().eval()
            for size in ((63, 95), (64, 96)):
                with self.subTest(model=name, size=size):
                    with torch.inference_mode():
                        output = model(torch.randn(1, 3, *size))
                    outputs = (output,) if isinstance(output, torch.Tensor) else output
                    self.assertEqual(len(outputs), head_count)
                    for logits in outputs:
                        self.assertEqual(logits.shape, (1, 2, *size))
                        self.assertTrue(torch.isfinite(logits).all())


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
