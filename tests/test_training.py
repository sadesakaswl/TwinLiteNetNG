import io
import math
import tempfile
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path

import torch
from torch import nn
from torchvision.io import write_jpeg, write_png

from twinlitenetng.cli import build_parser, main
from twinlitenetng.training import MatrixMuon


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


class TensorBoardTests(unittest.TestCase):
    def test_log_interval_must_be_positive(self) -> None:
        parser = build_parser()
        for value in ("0", "-1"):
            with self.subTest(value=value), redirect_stderr(io.StringIO()) as stderr:
                with self.assertRaises(SystemExit) as exc:
                    parser.parse_args(["train", "--log-interval", value])
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("--log-interval: must be a positive integer", stderr.getvalue())
        self.assertEqual(parser.parse_args(["train", "--log-interval", "2"]).log_interval, 2)

    def test_training_defaults_and_opt_out(self) -> None:
        parser = build_parser()
        args = parser.parse_args(["train"])
        self.assertIsNone(args.compile)  # Resolved after device selection.
        self.assertTrue(args.ema)
        self.assertIs(args.tensorboard, True)
        self.assertEqual(args.log_interval, 100)
        args = parser.parse_args(["train", "--no-compile", "--no-ema", "--no-tensorboard"])
        self.assertIs(args.compile, False)
        self.assertFalse(args.ema)
        self.assertFalse(args.tensorboard)
        self.assertEqual(parser.parse_args(["train", "--tensorboard", "custom"]).tensorboard, Path("custom"))

    def test_training_events_and_resume_on_cpu(self) -> None:
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        with tempfile.TemporaryDirectory() as temp, chdir(temp), redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            root = Path(temp)
            image = torch.randint(0, 256, (3, 36, 64), dtype=torch.uint8)
            mask = torch.zeros((1, 36, 64), dtype=torch.uint8)
            mask[:, :, :10] = 1
            mask[:, :, -10:] = 255
            for split, count in (("train", 4), ("val", 1)):
                photos, da, ll = (root / folder / split for folder in (
                    "images", "drivable_area_annotations", "lane_line_annotations",
                ))
                for folder in (photos, da, ll):
                    folder.mkdir(parents=True)
                for i in range(count):
                    write_jpeg(image, str(photos / f"{i}.jpg"))
                    write_png(mask, str(da / f"{i}.png"))
                    write_png(mask.flip(-1), str(ll / f"{i}.png"))

            models = root / "models"
            checkpoint = models / "checkpoint.pth.tar"
            train = [
                "train", "--task", "DA", "--data-root", temp, "--device", "cpu", "--num-workers", "0",
                "--save-dir", str(models), "--log-interval", "2",
            ]
            main([*train, "--batch-size", "2", "--max-epochs", "1"])
            state = torch.load(checkpoint, weights_only=True)
            self.assertEqual(state["global_step"], 2)
            self.assertEqual(state["updates"], 2)
            logs, = (root / "runs").iterdir()
            self.assert_events(EventAccumulator(str(logs)).Reload(), [2], [2])

            # Changing the loader length distinguishes the saved step from epoch * len(loader).
            main([*train, "--batch-size", "1", "--max-epochs", "2", "--resume", str(checkpoint)])
            self.assertEqual(torch.load(checkpoint, weights_only=True)["global_step"], 6)
            self.assert_events(EventAccumulator(str(logs)).Reload(), [2, 4, 6], [2, 6])

    def assert_events(self, events, train_steps: list[int], val_steps: list[int]) -> None:
        for tag in ("train/loss_mean", "train/loss_std", "optim/muon/grad_norm", "optim/adamw/grad_norm"):
            with self.subTest(tag=tag):
                scalars = events.Scalars(tag)
                self.assertEqual([event.step for event in scalars], train_steps)
                self.assertTrue(all(math.isfinite(event.value) and event.value >= 0 for event in scalars))

        loss = events.Scalars("Validation/Loss")
        self.assertEqual([event.step for event in loss], val_steps)
        self.assertTrue(all(math.isfinite(event.value) and event.value >= 0 for event in loss))
        self.assertEqual([event.value for event in loss],
                         [event.value for event in events.Scalars("Validation/BDD100K_Loss")])
        self.assertNotIn("Validation/CULane_LL_Loss", events.Tags()["scalars"])

        scores = events.Scalars("Validation/DA_mIoU")
        self.assertEqual([event.step for event in scores], val_steps)
        self.assertTrue(all(0 <= event.value <= 1 for event in scores))

        tags = events.Tags()["images"]
        self.assertTrue(tags, "no validation images were logged")
        for tag in tags:
            with self.subTest(tag=tag):
                images = events.Images(tag)
                self.assertEqual([event.step for event in images], val_steps)
                for image in images:
                    self.assertGreater(image.width, 0)
                    self.assertGreater(image.height, 0)
                    self.assertTrue(image.encoded_image_string)
