import unittest

import torch
from torch import nn
from torch.nn import functional as F

from twinlitenetng.model import MuonDecoder, SingleLiteNetPlus, TwinLiteNetPlus


class MuonDecoderTests(unittest.TestCase):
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
