import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from io import StringIO
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision.io import write_png

from twinlitenetng.cli import main
from twinlitenetng.culane import CULane, RawCULane
from twinlitenetng.data import PAD_ROWS, prepare_cuda_batch
from twinlitenetng.engine import DataOptions, evaluate
from twinlitenetng.losses import SegmentationLoss
from twinlitenetng.settings import Hyperparameters


class CULaneTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.root = Path(temp.name)
        self.bdd, self.culane = self.root / "bdd", self.root / "culane"
        self.hyp = Hyperparameters(prob_perspective=0, prob_hsv=0, prob_flip=0, prob_bilateral=0,
                                   prob_gaussian=0, prob_crop=0)
        image = torch.zeros(3, 40, 80, dtype=torch.uint8)
        mask = torch.zeros(1, 40, 80, dtype=torch.uint8)
        mask[:, 20:, :] = 255
        for split in ("train", "val"):
            for directory, tensor in (("images", image), ("lane_line_annotations", mask),
                                      ("drivable_area_annotations", mask)):
                path = self.bdd / directory / split / "bdd.png"
                path.parent.mkdir(parents=True)
                write_png(tensor, str(path))
        listing = self.culane / "list" / "train.txt"
        listing.parent.mkdir(parents=True)
        listing.write_text("/driver/clip/positive.png\n/driver/clip/negative.png\n")
        self.positive = self.culane / "driver/clip/positive.png"
        self.positive.parent.mkdir(parents=True)
        write_png(image, str(self.positive))
        write_png(image, str(self.positive.with_name("negative.png")))
        self.annotation = self.positive.with_suffix(".lines.txt")
        self.annotation.write_text("-10.0 30 40.1 30 43.8 15\n\n70 30 68 15\n")
        self.positive.with_name("negative.lines.txt").write_text("")
        listing.with_name("val.txt").write_text("/driver/val/validation.png\n")
        validation = self.culane / "driver/val/validation.png"
        validation.parent.mkdir(parents=True)
        write_png(image, str(validation))
        validation.with_suffix(".lines.txt").write_text("20 15 50 30\n")
        self.validation = validation

    def test_rasterization_and_empty_annotation(self) -> None:
        raw = RawCULane(self.culane, "train", "both", self.hyp)
        path, image, (da, mask) = raw[0]
        self.assertEqual(path, str(self.positive))
        self.assertIsNone(da)
        self.assertEqual(mask.shape, (1, *image.shape[-2:]))
        self.assertEqual(mask[0, 30, 0].item(), 255)  # Clip the off-image segment at the image boundary.
        self.assertEqual(mask[0, 24, 69].item(), 255)
        self.assertEqual(mask[0, 30, 55].item(), 0)  # Separate lanes must not connect.
        _, image, (da, lane) = CULane(self.culane, "train", "both", self.hyp)[1]
        self.assertEqual(image.shape, (3, 384, 640))
        self.assertTrue((image[:, :PAD_ROWS] == 114).all())
        self.assertEqual(da.count_nonzero().item(), 0)
        self.assertTrue((lane[0] == 1).all())
        self.assertEqual(lane[1].count_nonzero().item(), 0)

    def test_bad_annotation_is_not_treated_as_background(self) -> None:
        raw = RawCULane(self.culane, "train", "LL", self.hyp)
        self.annotation.write_text("12 34 56\n")
        with self.assertRaisesRegex(ValueError, r"positive\.lines\.txt:1"):
            raw[0]
        self.annotation.unlink()
        with self.assertRaisesRegex(FileNotFoundError, r"positive\.lines\.txt"):
            raw[0]

    def test_mixed_train_and_separate_validation(self) -> None:
        cpu = torch.device("cpu")
        for task in ("LL", "both"):
            with self.subTest(task=task):
                data = DataOptions(self.bdd, 3, 0, task, False)
                paths, images, targets = next(iter(data.loader("train", self.hyp, cpu)))
                self.assertEqual(images.shape, (3, 3, 384, 640))
                self.assertEqual(len(targets), 2 if task == "both" else 1)
                self.assertTrue((targets[-1].sum(dim=1) == 1).all())
                if task == "both":
                    for i, path in enumerate(paths):
                        self.assertTrue((targets[0][i].sum(dim=0) == int(path.endswith("bdd.png"))).all())
                validation = data.validation_loaders(self.hyp, cpu)
                self.assertEqual(list(validation), ["BDD100K", "CULane"])
                bdd_paths, _, bdd_targets = next(iter(validation["BDD100K"]))
                paths, _, targets = next(iter(validation["CULane"]))
                self.assertTrue(bdd_paths[0].endswith("bdd.png"))
                self.assertEqual(len(bdd_targets), 2 if task == "both" else 1)
                self.assertEqual(tuple(paths), (str(self.validation),))
                self.assertEqual(len(targets), 1)
                self.assertGreater(targets[0][:, 1].count_nonzero().item(), 0)
        da = DataOptions(self.bdd, 3, 0, "DA", False)
        self.assertEqual(len(da.loader("train", self.hyp, cpu).dataset), 1)
        self.assertEqual(list(da.validation_loaders(self.hyp, cpu)), ["BDD100K"])

    def test_culane_validation_requires_a_nonempty_list(self) -> None:
        listing = self.culane / "list" / "val.txt"
        listing.unlink()
        cpu = torch.device("cpu")
        data = DataOptions(self.bdd, 3, 0, "LL", False)
        with self.assertRaisesRegex(FileNotFoundError, "CULane val split is required.*val.txt"):
            data.validation_loaders(self.hyp, cpu)
        listing.write_text("")
        with self.assertRaisesRegex(ValueError, "No photos listed.*val.txt"):
            data.validation_loaders(self.hyp, cpu)

    def test_culane_evaluation_scores_lane_head_only(self) -> None:
        class DualHead(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.scale = nn.Parameter(torch.ones(()))

            def forward(self, image):
                lane = image[:, :2] * self.scale
                return lane.flip(1), lane

        classes = torch.tensor([[[1, 0], [1, 0]], [[0, 1], [0, 1]]], dtype=torch.uint8)
        image = torch.nn.functional.pad(torch.cat((classes * 255, torch.zeros_like(classes[:1]))),
                                        (0, 0, PAD_ROWS, PAD_ROWS))
        output = StringIO()
        with redirect_stdout(output):
            model = DualHead()
            evaluate(model, DataLoader([("bdd", image, (classes, classes.flip(0)))]), "both", False)
            evaluate(model, DataLoader([("culane", image, (classes,))]), "both", False, dataset="CULane")
        self.assertIn("BDD100K Lane Line: Acc(0.000) IoU(0.000)", output.getvalue())
        self.assertIn("CULane Lane Line: Acc(1.000) IoU(1.000)", output.getvalue())
        self.assertNotIn("CULane Drivable Area", output.getvalue())

    def test_lane_tasks_require_culane_but_da_does_not(self) -> None:
        self.culane.rename(self.root / "other")
        cpu = torch.device("cpu")
        for task in ("LL", "both"):
            with self.subTest(task=task):
                data = DataOptions(self.bdd, 3, 0, task, False)
                with self.assertRaisesRegex(FileNotFoundError, "CULane train split is required.*train.txt"):
                    data.loader("train", self.hyp, cpu)
                with self.assertRaisesRegex(FileNotFoundError, "CULane val split is required.*val.txt"):
                    data.validation_loaders(self.hyp, cpu)
        da = DataOptions(self.bdd, 3, 0, "DA", False)
        self.assertEqual(len(da.loader("train", self.hyp, cpu).dataset), 1)
        self.assertEqual(list(da.validation_loaders(self.hyp, cpu)), ["BDD100K"])

    def test_mixed_dual_head_training_on_cpu(self) -> None:
        output = self.root / "run"
        # Use unequal validation counts to check the combined loss's weighting.
        negative = self.validation.with_name("negative.png")
        negative.write_bytes(self.validation.read_bytes())
        negative.with_suffix(".lines.txt").write_text("")
        listing = self.culane / "list" / "val.txt"
        with listing.open("a") as file:
            file.write("/driver/val/negative.png\n")
        common = ["--task", "both", "--device", "cpu", "--num-workers", "0",
                  "--batch-size", "3", "--data-root", str(self.bdd)]
        log = StringIO()
        with redirect_stdout(log):
            main(["train", *common, "--max-epochs", "1", "--save-dir", str(output),
                  "--tensorboard", str(output / "events"), "--no-ema"])
        state = torch.load(output / "checkpoint.pth.tar", weights_only=True)
        self.assertEqual(state["global_step"], 1)
        self.assertTrue(all(torch.isfinite(value).all() for value in state["state_dict"].values()))
        self.assertIn("CULane Lane Line:", log.getvalue())

        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        events = EventAccumulator(str(output / "events")).Reload()
        for tag in ("Validation/Loss", "Validation/BDD100K_Loss", "Validation/CULane_LL_Loss",
                    "Validation/DA_mIoU", "Validation/LL_IoU", "Validation/CULane_LL_IoU"):
            scalars = events.Scalars(tag)
            self.assertEqual([event.step for event in scalars], [1])
            self.assertTrue(torch.isfinite(torch.tensor(scalars[0].value)))
        bdd = events.Scalars("Validation/BDD100K_Loss")[0].value
        culane = events.Scalars("Validation/CULane_LL_Loss")[0].value
        self.assertAlmostEqual(events.Scalars("Validation/Loss")[0].value, (bdd + 2 * culane) / 3, places=6)

        log = StringIO()
        with redirect_stdout(log):
            main(["eval", *common, "--weight", str(output / "model_0.pth")])
        self.assertIn("BDD100K Lane Line:", log.getvalue())
        self.assertIn("CULane Lane Line:", log.getvalue())
        self.assertNotIn("CULane Drivable Area:", log.getvalue())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_raw_mixed_cuda_batch(self) -> None:
        data = DataOptions(self.bdd, 3, 0, "both", False)
        loader = data.loader("train", self.hyp, torch.device("cuda"), cuda_transforms=True)
        paths, images, targets = next(iter(loader))
        self.assertEqual(images.device.type, "cuda")
        raw = {sample[0]: sample for sample in loader.dataset}
        _, expected, labels = prepare_cuda_batch([raw[path] for path in paths], "cpu", self.hyp, True)
        torch.testing.assert_close(images.cpu(), expected, atol=1, rtol=0)
        for actual, expected in zip(targets, labels, strict=True):
            torch.testing.assert_close(actual.cpu(), expected)
        val = data.validation_loaders(self.hyp, torch.device("cuda"), cuda_transforms=True)["CULane"]
        _, images, targets = next(iter(val))
        self.assertEqual(images.device.type, "cuda")
        self.assertEqual(len(targets), 1)
        self.assertEqual(targets[0].device.type, "cuda")

    def test_da_loss_ignores_missing_rows_without_diluting_valid_rows(self) -> None:
        # Compare mixed, all-CULane and BDD-only cases at fixed LL logits/targets.
        logits = torch.linspace(-1, 1, 3 * 2 * (2 * PAD_ROWS + 2) * 2).reshape(3, 2, -1, 2)
        da = logits.clone().requires_grad_()
        ll = logits.flip(1)
        target = torch.tensor([[[[1, 0], [1, 0]], [[0, 1], [0, 1]]]], dtype=torch.float32)
        lanes = target.repeat(3, 1, 1, 1)
        mixed_da = torch.cat((target, torch.zeros_like(target).repeat(2, 1, 1, 1)))
        hyp = replace(self.hyp, gamma1=0.75)  # Fractional exponent must also handle an all-ignored DA batch.
        combined = SegmentationLoss(hyp, "both", ignore_missing_da=True)
        mixed = combined((da, ll), (mixed_da, lanes))
        ll_only = SegmentationLoss(hyp, "LL")((ll,), (lanes,))
        ref = da[:1].detach().requires_grad_()
        da_only = SegmentationLoss(hyp, "DA")((ref,), (target,))
        torch.testing.assert_close(torch.stack(mixed), torch.stack(ll_only) + torch.stack(da_only))
        gradient, = torch.autograd.grad(sum(mixed), da)
        reference, = torch.autograd.grad(sum(da_only), ref)
        torch.testing.assert_close(gradient[:1], reference)
        self.assertEqual(gradient[1:].count_nonzero().item(), 0)
        ignored = combined((da, ll), (torch.zeros_like(mixed_da), lanes))
        torch.testing.assert_close(torch.stack(ignored), torch.stack(ll_only), atol=0, rtol=0)
        gradient, = torch.autograd.grad(sum(ignored), da)
        self.assertEqual(gradient.count_nonzero().item(), 0)
