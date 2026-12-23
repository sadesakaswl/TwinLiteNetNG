import os
import random
import shutil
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
from twinlitenetng.data import BDD100K, CULane, PAD_ROWS, RawBDD100K, RawCULane, collate_raw, prepare_cuda_batch
from twinlitenetng.engine import DataOptions, ModelEMA, evaluate
from twinlitenetng.settings import Hyperparameters
from twinlitenetng.training import SegmentationLoss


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


class GPUDataTests(unittest.TestCase):
    def test_ema_tensor_schedule_matches_reference(self) -> None:
        model = torch.nn.BatchNorm2d(3)
        reference = ModelEMA(model)
        compiled = ModelEMA(model, compile=True)
        # The CUDA integration test runs Inductor; verify the schedule separately.
        with torch.no_grad(), torch.compiler.set_stance("force_eager"):
            for previous in (0, 1, 2000, 35000):
                model.weight.add_(0.25)
                model.running_mean.add_(0.5)
                model.num_batches_tracked.add_(1)
                reference.updates = previous
                compiled.updates.fill_(previous)
                reference.update()
                compiled.update()
                self.assertEqual(int(compiled.updates), previous + 1)
                torch.testing.assert_close(compiled.model.state_dict(), reference.model.state_dict())
                self.assertEqual(compiled.model.num_batches_tracked.item(), 0)

    def test_compiled_training_requires_cuda(self) -> None:
        with self.assertRaisesRegex(ValueError, "requires a CUDA device"):
            from twinlitenetng.engine import DataOptions, TrainingOptions, train

            data = DataOptions(self.root, 1, 0, "both", False)
            train(TrainingOptions("nano", data, torch.device("cpu"), 1, self.root, None, False, True), self.hyp)

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv("TWIN_TEST_COMPILE") == "1", "slow CUDA compile test")
    def test_compiled_training_resume(self) -> None:
        # Exercise compiled batches, the eager tail and the next epoch's new learning rate.
        for folder in ("images", "drivable_area_annotations", "lane_line_annotations"):
            directory = self.root / folder / "train"
            for i in range(2, 8):
                shutil.copyfile(directory / f"{i % 2}.png", directory / f"{i}.png")
        culane = self.root.parent / "culane"
        (culane / "list").mkdir(parents=True)
        for split in ("train", "val"):
            shutil.copyfile(self.root / "images" / split / "0.png", culane / f"{split}.png")
            (culane / f"{split}.lines.txt").write_text("14 8 22 21\n")
            (culane / "list" / f"{split}.txt").write_text(f"/{split}.png\n")
        output = self.root / "run"
        args = ["train", "--device", "cuda", "--config", "nano",
                "--batch-size", "2", "--num-workers", "0", "--data-root", str(self.root), "--save-dir", str(output)]
        checkpoint = output / "checkpoint.pth.tar"
        # Alternate sampled and unsampled steps under strict compilation.
        args.extend(["--tensorboard", str(output / "events"), "--log-interval", "2"])
        with torch._dynamo.config.patch(error_on_recompile=True):
            main([*args, "--max-epochs", "2"])
        # Resume creates a new optimizer instance and can require a new graph.
        main([*args, "--max-epochs", "3", "--resume", str(checkpoint)])
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.assertEqual(state["updates"], 15)
        self.assertEqual(state["global_step"], 15)
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        events = EventAccumulator(str(output / "events")).Reload()
        self.assertEqual([e.step for e in events.Scalars("train/loss_mean")], [2, 4, 5, 6, 8, 10, 12, 14, 15])
        self.assertGreater(events.Scalars("train/vram_reserved_mib")[-1].value, 0)
        self.assertEqual([e.step for e in events.Scalars("optim/muon/grad_norm")], list(range(2, 16, 2)))
        for name in ("muon", "adamw"):
            self.assertTrue(state["optimizers"][name]["state"])
        self.assertTrue(all(torch.isfinite(value).all() for value in state["state_dict"].values()))

    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "bdd100k"
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        self.addCleanup(random.setstate, random.getstate())
        self.hyp = Hyperparameters(
            shear=8, width_crop=23, height_crop=14, prob_perspective=1, prob_hsv=1,
            prob_flip=1, prob_bilateral=1, prob_gaussian=1, prob_crop=1,
        )
        self.samples = []
        generator = torch.Generator().manual_seed(7)
        for i, (h, w) in enumerate(((24, 37), (31, 49))):
            image = torch.randint(0, 256, (3, h, w), generator=generator, dtype=torch.uint8)
            da = torch.ones(1, h - 5, w - 3, dtype=torch.uint8)
            da[:, :, da.shape[-1] // 2:] = 255
            ll = torch.zeros(1, h + 2, w + 4, dtype=torch.uint8)
            ll[:, :, :ll.shape[-1] // 2] = 255
            self.samples.append((image, da, ll))
            for split in ("train", "val"):
                for folder, tensor in zip(("images", "drivable_area_annotations", "lane_line_annotations"),
                                          (image, da, ll), strict=True):
                    path = self.root / folder / split / f"{i}.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    write_png(tensor, str(path))

    def assert_prepared(self, images: torch.Tensor, targets: tuple, device: str) -> None:
        self.assertEqual(images.shape, (2, 3, 384, 640))
        self.assertEqual(images.dtype, torch.uint8)
        self.assertEqual(images.device.type, device)
        self.assertTrue((images[:, :, :12] == 114).all())
        self.assertTrue((images[:, :, -12:] == 114).all())
        for target in targets:
            self.assertEqual(target.shape, (2, 2, 360, 640))
            self.assertEqual(target.dtype, torch.float32)
            self.assertEqual(target.device.type, device)
            self.assertTrue(((target == 0) | (target == 1)).all())
            self.assertTrue((target.sum(dim=1) == 1).all())

    def test_raw_and_default_cpu_loader(self) -> None:
        raw = RawBDD100K(self.root, "train", "both", self.hyp)
        batch = next(iter(DataLoader(raw, batch_size=2, collate_fn=collate_raw)))
        self.assertEqual(len(batch), 2)
        for i, (path, image, masks) in enumerate(batch):
            self.assertEqual(path, str(self.root / "images" / "train" / f"{i}.png"))
            for actual, expected in zip((image, *masks), self.samples[i], strict=True):
                self.assertEqual(actual.device.type, "cpu")
                torch.testing.assert_close(actual, expected)

        dataset = BDD100K(self.root, "val", "both", self.hyp)
        paths, images, targets = next(iter(DataLoader(dataset, batch_size=2)))
        self.assertEqual(paths, tuple(str(path) for path in dataset.paths))
        self.assert_prepared(images, targets, "cpu")
        da, ll = targets
        self.assertTrue((da[:, 1, :, 0] == 0).all())  # Label value 1 is background.
        self.assertTrue((da[:, 1, :, -1] == 1).all())
        self.assertTrue((ll[:, 1, :, 0] == 1).all())
        self.assertTrue((ll[:, 1, :, -1] == 0).all())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA is unavailable")
    def test_pinned_batches_prepare_on_cuda(self) -> None:
        device = torch.device("cuda")
        for split, task in (("train", "both"), ("val", "LL")):
            with self.subTest(split=split, task=task):
                loader = DataLoader(
                    RawBDD100K(self.root, split, task, self.hyp), batch_size=2, collate_fn=collate_raw,
                    pin_memory=True, num_workers=1, multiprocessing_context="spawn",
                )
                batch, = loader
                for _, image, masks in batch:
                    self.assertTrue(image.is_pinned())
                    self.assertTrue(all(mask.is_pinned() for mask in masks))

                random.seed(17)
                cpu_paths, cpu_images, cpu_targets = next(iter(DataLoader(
                    BDD100K(self.root, split, task, self.hyp), batch_size=2,
                )))
                training = split == "train"
                random.seed(17)
                prepare_cuda_batch(batch, device, self.hyp, training)  # Warm up CUDA outside the sync check.
                torch.cuda.synchronize()
                random.seed(17)
                sync_mode = torch.cuda.get_sync_debug_mode()
                try:
                    torch.cuda.set_sync_debug_mode("error")
                    paths, images, targets = prepare_cuda_batch(batch, device, self.hyp, training)
                finally:
                    torch.cuda.set_sync_debug_mode(sync_mode)

                self.assertEqual(paths, cpu_paths)
                if training:
                    # Changing the random warp, gains and blur radii must reuse the kernels.
                    with torch._dynamo.config.patch(error_on_recompile=True):
                        for seed in (2, 5, 11):
                            random.seed(seed)
                            prepare_cuda_batch(batch, device, self.hyp, training)
                self.assert_prepared(images, targets, "cuda")
                # Backend interpolation and rounding can differ at pixel boundaries.
                torch.testing.assert_close(images.cpu(), cpu_images, atol=1, rtol=0)
                for actual, expected in zip(targets, cpu_targets, strict=True):
                    self.assertLess((actual.cpu() != expected).float().mean().item(), 1e-4)
