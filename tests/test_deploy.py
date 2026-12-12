import unittest

import torch

from twinlitenetng.cli import build_parser
from twinlitenetng.deploy import CompiledInference
from twinlitenetng.model import SingleLiteNetPlus, TwinLiteNetPlus


class DeployTests(unittest.TestCase):
    def setUp(self) -> None:
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)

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
                model = model_type("muon-nano").eval()
                wrapped = CompiledInference(model).eval()
                torch.testing.assert_close(wrapped(image), model(image))
