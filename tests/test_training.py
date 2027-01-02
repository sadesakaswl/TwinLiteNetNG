import io
import json
import math
import tempfile
import unittest
from contextlib import chdir, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
from torchvision.io import write_jpeg, write_png

from twinlitenetng.cli import build_parser, main
from twinlitenetng.data import LABEL_SIZE, PAD_ROWS, LaneNegatives
from twinlitenetng.settings import Hyperparameters
from twinlitenetng.training import SegmentationLoss, TrainingObjective


class TrainingPrecisionTests(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_forward_uses_fp32(self):
        model = torch.nn.Conv2d(3, 2, 1, device="cuda")
        objective = TrainingObjective(model, SegmentationLoss(Hyperparameters(), "da"))
        images = torch.zeros(1, 3, 2 * PAD_ROWS + 3, 4, device="cuda", dtype=torch.uint8)
        target = torch.zeros(1, 2, 3, 4, device="cuda")
        target[:, 0] = 1
        model.register_forward_hook(lambda _, inputs, output: self.assertEqual(output.dtype, torch.float32))
        objective(images, (target,))


class IDDTests(unittest.TestCase):
    def test_idd_only_supervises_valid_da_pixels(self):
        class Heads(torch.nn.Module):
            def forward(self, x):
                return da[:len(x)], ll[:len(x)]

        shape = (3, 2, 2 * PAD_ROWS + 3, 4)
        da = torch.zeros(shape, requires_grad=True)
        ll = torch.zeros(shape, requires_grad=True)
        objective = TrainingObjective(Heads(), SegmentationLoss(Hyperparameters(), "both"))
        photo = torch.zeros(1, 3, *shape[-2:])
        target = torch.zeros(1, 2, 3, 4)
        target[:, 0] = 1
        road = target.flip(1)
        road[:, :, 0] = 0
        negative = (photo, torch.ones(1, 3, 4, dtype=torch.bool))
        loss, _ = objective(photo, (target, target), negative, (photo, road))
        loss.backward()
        self.assertEqual(da.grad[1, :, PAD_ROWS].count_nonzero(), 0)
        self.assertLess(da.grad[1, 1, PAD_ROWS + 1, 0], 0)
        self.assertEqual(ll.grad[1].count_nonzero(), 0)
        self.assertGreater(ll.grad[0].count_nonzero(), 0)
        self.assertGreater(ll.grad[2].count_nonzero(), 0)
        self.assertEqual(da.grad[2].count_nonzero(), 0)


class LaneNegativeTests(unittest.TestCase):
    def test_only_reviewed_lane_pixels_receive_extra_gradients(self):
        class Heads(torch.nn.Module):
            def forward(self, x):
                return da[:len(x)], ll[:len(x)]

        shape = (2, 2, 2 * PAD_ROWS + 3, 4)
        da = torch.randn(shape, requires_grad=True)
        ll = torch.randn(shape, requires_grad=True)
        objective = TrainingObjective(Heads(), SegmentationLoss(Hyperparameters(), "both"))
        photo = torch.zeros(1, 3, *shape[-2:])
        target = torch.zeros(1, 2, 3, 4)
        target[:, 0] = 1
        mask = torch.zeros(1, 3, 4, dtype=torch.bool)
        mask[0, 1, 2] = True
        base, _ = objective(photo, (target, target))
        mixed, _ = objective(photo, (target, target), (photo, mask))
        (mixed - base).backward()
        self.assertEqual(da.grad.count_nonzero(), 0)
        self.assertEqual(ll.grad.count_nonzero(), 2)
        self.assertGreater(ll.grad[1, 1, PAD_ROWS + 1, 2], 0)
        self.assertLess(ll.grad[1, 0, PAD_ROWS + 1, 2], 0)

    def test_reviewed_box_resizes_inside_original_bounds(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "reviewed.csv"
            write_png(torch.zeros(3, 720, 1280, dtype=torch.uint8), str(path.parent / "road.png"))
            path.write_text("image,x1,y1,x2,y2\nroad.png,1,3,11,15\nroad.png,-1,0,20,20\n")
            dataset = LaneNegatives(path)
            image, mask = dataset[0]
            self.assertEqual(image.shape, (3, 384, 640))
            expected = torch.zeros(LABEL_SIZE, dtype=torch.bool)
            expected[2:7, 1:5] = True
            torch.testing.assert_close(mask, expected)
            with self.assertRaisesRegex(ValueError, "Invalid LL negative box"):
                dataset[1]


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
        self.assertEqual(args.idd_root, Path("../IDD"))
        self.assertIsNone(parser.parse_args(["train", "--no-idd"]).idd_root)
        self.assertIsNone(args.compile)  # Resolved after device selection.
        self.assertTrue(args.ema)
        self.assertIs(args.tensorboard, True)
        self.assertEqual(args.log_interval, 100)
        args = parser.parse_args(["train", "--no-compile", "--no-ema", "--no-tensorboard"])
        self.assertIs(args.compile, False)
        self.assertFalse(args.ema)
        self.assertFalse(args.tensorboard)
        self.assertEqual(parser.parse_args(["train", "--tensorboard", "custom"]).tensorboard, Path("custom"))

    @patch.object(torch.accelerator, "current_accelerator", return_value=None)
    def test_training_events_and_resume_on_cpu(self, _current) -> None:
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

            idd_images = root / "leftImg8bit/train/1"
            idd_labels = root / "gtFine/train/1"
            idd_images.mkdir(parents=True)
            idd_labels.mkdir(parents=True)
            write_jpeg(image, str(idd_images / "frame_leftImg8bit.jpg"))
            (idd_labels / "frame_gtFine_polygons.json").write_text(json.dumps({
                "imgWidth": 64, "imgHeight": 36,
                "objects": [{"label": "road", "polygon": [[0, 20], [63, 20], [63, 35], [0, 35]]}],
            }))
            models = root / "models"
            checkpoint = models / "checkpoint.pth.tar"
            train = [
                "train", "--task", "DA", "--data-root", temp, "--num-workers", "0",
                "--save-dir", str(models), "--log-interval", "2", "--idd-root", temp,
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
        for tag in ("train/loss_mean", "train/loss_std", "optim/adamw/grad_norm"):
            with self.subTest(tag=tag):
                scalars = events.Scalars(tag)
                self.assertEqual([event.step for event in scalars], train_steps)
                self.assertTrue(all(math.isfinite(event.value) and event.value >= 0 for event in scalars))

        loss = events.Scalars("Validation/Loss")
        self.assertEqual([event.step for event in loss], val_steps)
        self.assertTrue(all(math.isfinite(event.value) and event.value >= 0 for event in loss))
        self.assertNotIn("Validation/BDD100K_Loss", events.Tags()["scalars"])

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
