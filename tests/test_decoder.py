import tempfile
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from twinlitenetng.engine import create_model, load_model
from twinlitenetng.model import ConvNormAct, ConvSwiGLU, GroupRMSNorm, SingleLiteNetPlus, TwinLiteNetPlus, UpBlock


class DecoderTests(unittest.TestCase):
    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_single_and_twin_decoder_layout(self):
        single = SingleLiteNetPlus("nano")
        twin = TwinLiteNetPlus("nano")
        for decoder in (single.decoder, twin.decoder_da, twin.decoder_ll):
            for block in (decoder.coarse, decoder.fine):
                self.assertIsInstance(block, UpBlock)
                self.assertIsInstance(block.fuse, nn.Sequential)
                self.assertEqual(list(map(type, block.fuse)), [ConvNormAct, ConvNormAct])
                for layer in block.fuse:
                    self.assertEqual(list(map(type, layer)), [nn.Conv2d, GroupRMSNorm, nn.SiLU])
            for up in (decoder.coarse.up, decoder.fine.up, decoder.up):
                self.assertIsInstance(up, nn.Sequential)
                self.assertEqual(list(map(type, up)), [nn.ConvTranspose2d, GroupRMSNorm, nn.SiLU])
            self.assertEqual((decoder.up[0].in_channels, decoder.up[0].out_channels), (8, 2))
            self.assertIsInstance(decoder.classifier, nn.Conv2d)
            self.assertEqual((decoder.classifier.in_channels, decoder.classifier.out_channels), (2, 2))

    def test_conv_swiglu_refines_each_decoder_stage_independently(self):
        model = TwinLiteNetPlus("nano")
        blocks = [block for head in (model.decoder_da, model.decoder_ll) for block in (head.coarse, head.fine)]
        self.assertEqual(sum(isinstance(m, ConvSwiGLU) for m in model.modules()), 4)
        for block in blocks:
            layer = block.refine
            channels = block.up[0].out_channels
            self.assertEqual(layer.spatial.groups, 2 * channels)
            self.assertEqual(layer.spatial.kernel_size, (3, 3))
            x = torch.randn(1, block.up[0].in_channels, 4, 6)
            rgb = torch.randn(1, 3, 8, 12)
            fused = block.fuse(torch.cat((block.up(x), rgb), dim=1))
            z = layer.norm(fused.movedim(1, -1))
            gate = F.silu(layer.spatial(layer.gate(z).movedim(-1, 1)))
            update = layer.proj(gate.movedim(1, -1) * layer.value(z))
            torch.testing.assert_close(block(x, rgb), fused + update.movedim(-1, 1))

    @torch.no_grad()
    def test_rgb_skips_and_raw_logits_for_odd_and_even_inputs(self):
        for model in (SingleLiteNetPlus("nano"), TwinLiteNetPlus("nano")):
            model.eval()
            twin = isinstance(model, TwinLiteNetPlus)
            decoders = (model.decoder_da, model.decoder_ll) if twin else (model.decoder,)
            logits = {}
            for decoder in decoders:
                decoder.classifier.register_forward_hook(lambda m, _, y: logits.update({m: y}))
            for size in ((61, 93), (64, 96)):
                with self.subTest(model=type(model).__name__, size=size):
                    image = torch.randn(1, 3, *size)
                    half = F.avg_pool2d(image, 3, 2, 1)
                    quarter = F.avg_pool2d(half, 3, 2, 1)
                    output = model(image)
                    for decoder, y in zip(decoders, output if twin else (output,), strict=True):
                        self.assertEqual(y.shape, (1, 2, *size))
                        self.assertTrue(torch.isfinite(y).all())
                        torch.testing.assert_close(y, logits[decoder.classifier])
                        x = torch.randn(1, decoder.coarse.up[0].in_channels, 8, 12)
                        self.assertEqual(decoder(x, half, quarter, size).shape, y.shape)

    def test_twin_gradients_reach_only_the_selected_decoder_and_shared_encoder(self):
        model = TwinLiteNetPlus("nano")
        heads = (model.decoder_da, model.decoder_ll)
        for index, active in enumerate(heads):
            model.zero_grad(set_to_none=True)
            model(torch.randn(1, 3, 64, 96))[index].square().mean().backward()
            self.assertTrue(all(p.grad is not None for p in active.parameters()))
            self.assertTrue(all(p.grad is None for p in heads[1 - index].parameters()))
            self.assertTrue(any(p.grad is not None for p in model.encoder.parameters()))

    def test_group_rms_norm_reduces_channels_and_space_without_centering(self):
        norm = GroupRMSNorm(2, 4)
        x = torch.arange(1, 33, dtype=torch.float32).reshape(2, 4, 2, 2)
        groups = x.reshape(2, 2, -1)
        expected = groups / (groups.square().mean(-1, keepdim=True) + norm.eps).sqrt()
        torch.testing.assert_close(norm(x), expected.reshape_as(x))
        large = (x * 1000).half()
        torch.testing.assert_close(norm.half()(large), norm.float()(large.float()).half())

    def test_load_model_rejects_legacy_weights(self):
        device = torch.device("cpu")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.pth"
            for task, key in (
                ("DA", "up_1.conv.weight"),
                ("both", "up_1_da.conv.weight"),
                ("both", "up_1_ll.conv.weight"),
                ("both", "encoder.level1.1.running_mean"),
            ):
                with self.subTest(task=task, key=key):
                    weights = create_model("nano", task, device).state_dict()
                    weights[key] = torch.ones(1)
                    torch.save({"state_dict": weights}, path)
                    with self.assertRaises(RuntimeError) as error:
                        load_model("nano", task, path, device, False)
                    self.assertIn(f'Unexpected key(s) in state_dict: "{key}"', str(error.exception))
