import unittest

import torch
from torch import nn

from twinlitenetng.cli import build_parser
from twinlitenetng.deploy import CompiledInference, fuse_for_inference
from twinlitenetng.model import SingleLiteNetPlus, TwinLiteNetPlus


def _matrix_counts(model: nn.Module) -> tuple[int, int]:
    matrices = [param for param in model.parameters() if param.ndim == 2]
    return len(matrices), sum(param.numel() for param in matrices)


class DeployTests(unittest.TestCase):
    def setUp(self) -> None:
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)

    @torch.no_grad()
    def test_fusion_preserves_cpu_logits_and_leaves_original_unchanged(self) -> None:
        for model_type in (SingleLiteNetPlus, TwinLiteNetPlus):
            with self.subTest(model=model_type.__name__), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(0)
                model = model_type().cpu().eval()

                original_state = {name: value.clone() for name, value in model.state_dict().items()}
                matrix_counts = _matrix_counts(model)
                bn_count = sum(isinstance(layer, nn.BatchNorm2d) for layer in model.modules())
                x = torch.randn(1, 3, 63, 95, device="cpu")
                expected = model(x)

                fused = fuse_for_inference(model)

                self.assertIsNot(fused, model)
                self.assertTrue(all(not layer.training for layer in fused.modules()))
                self.assertTrue(all(not layer.training for layer in model.modules()))
                self.assertEqual(bn_count, 0)
                self.assertTrue(any(isinstance(layer, nn.GroupNorm) for layer in fused.modules()))
                torch.testing.assert_close(fused(x), expected, rtol=1e-4, atol=1e-5)

                current_state = model.state_dict()
                torch.testing.assert_close(current_state, original_state, rtol=0, atol=0)
                self.assertEqual(_matrix_counts(model), matrix_counts)
                self.assertEqual(sum(isinstance(layer, nn.BatchNorm2d) for layer in model.modules()), bn_count)
                original_storage = {value.untyped_storage().data_ptr() for value in current_state.values()}
                fused_storage = {value.untyped_storage().data_ptr() for value in fused.state_dict().values()}
                self.assertTrue(original_storage.isdisjoint(fused_storage))

    @torch.inference_mode()
    def test_compile_is_opt_in_and_wraps_both_output_formats(self) -> None:
        parser = build_parser()
        for command in ("eval", "infer"):
            args = [command, "--weight", "model.pth"]
            if command == "infer":
                args.extend(["--source", "photo.jpg"])
            self.assertFalse(parser.parse_args(args).compile)
            self.assertTrue(parser.parse_args([*args, "--compile"]).compile)

        # Keep CPU unit tests independent of the platform compiler toolchain.
        with torch.compiler.set_stance("force_eager"):
            image = torch.randn(1, 3, 64, 96)
            for model_type in (SingleLiteNetPlus, TwinLiteNetPlus):
                model = fuse_for_inference(model_type("nano").eval())
                wrapped = CompiledInference(model).eval()
                torch.testing.assert_close(wrapped(image), model(image))

    def test_rejects_training_muon_model(self) -> None:
        with self.assertRaises(ValueError):
            fuse_for_inference(TwinLiteNetPlus("nano").train())

    def test_rejects_unsupported_eval_module(self) -> None:
        with self.assertRaises(ValueError):
            fuse_for_inference(nn.Identity().eval())
