import os
import random
import shutil
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader
from torchvision.io import write_png

from twinlitenetng.cli import main
from twinlitenetng.data import BDD100K, RawBDD100K, collate_raw, prepare_cuda_batch
from twinlitenetng.engine import DataOptions, ModelEMA
from twinlitenetng.settings import Hyperparameters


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
            from twinlitenetng.engine import TrainingOptions, train

            data = DataOptions(self.root, 1, 0, "both", False)
            train(TrainingOptions("nano", data, torch.device("cpu"), 1, self.root, None, False, True), self.hyp)

    @unittest.skipUnless(torch.cuda.is_available() and os.getenv("TWIN_TEST_COMPILE") == "1", "slow CUDA compile test")
    def test_compiled_training_resume(self) -> None:
        # Exercise compiled batches, the eager tail and the next epoch's new learning rate.
        # Isolate this run from compiled graphs for unrelated test fixture sizes.
        torch._dynamo.reset()
        for folder in ("images", "drivable_area_annotations", "lane_line_annotations"):
            for split, count in (("train", 9), ("val", 5)):
                directory = self.root / folder / split
                for i in range(1, count):
                    shutil.copyfile(directory / "0.png", directory / f"{i}.png")
        output = self.root / "run"
        args = ["train", "--no-idd", "--config", "nano",
                "--batch-size", "2", "--num-workers", "0", "--data-root", str(self.root), "--save-dir", str(output)]
        checkpoint = output / "checkpoint.pth.tar"
        # Alternate sampled and unsampled steps under strict compilation.
        args.extend(["--tensorboard", str(output / "events"), "--log-interval", "2", "--verbose"])
        with torch._dynamo.config.patch(error_on_recompile=True):
            main([*args, "--max-epochs", "2"])
            main([*args, "--max-epochs", "3", "--resume", str(checkpoint)])
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        self.assertEqual(state["updates"], 15)
        self.assertEqual(state["global_step"], 15)
        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        events = EventAccumulator(str(output / "events")).Reload()
        self.assertEqual([e.step for e in events.Scalars("train/loss_mean")], [2, 4, 5, 6, 8, 10, 12, 14, 15])
        self.assertGreater(events.Scalars("train/vram_reserved_mib")[-1].value, 0)
        self.assertEqual([e.step for e in events.Scalars("optim/adamw/grad_norm")], list(range(2, 16, 2)))
        self.assertTrue(state["scaler"])
        validation = events.Scalars("Validation/Loss")
        self.assertEqual(len(validation), 3)
        self.assertTrue(all(torch.isfinite(torch.tensor(event.value)) for event in validation))
        self.assertTrue(state["optimizer"]["state"])
        self.assertTrue(state["optimizer"]["param_groups"][0]["fused"])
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

    def test_all_tasks_load_bdd100k_only(self) -> None:
        for task, head_count in (("DA", 1), ("LL", 1), ("both", 2)):
            for split in ("train", "val"):
                with self.subTest(task=task, split=split):
                    data = DataOptions(self.root, 2, 0, task, False)
                    paths, images, targets = next(iter(data.loader(split, self.hyp, torch.device("cpu"))))
                    self.assertCountEqual(paths, [str(self.root / "images" / split / f"{i}.png") for i in range(2)])
                    self.assertEqual(len(targets), head_count)
                    self.assert_prepared(images, targets, "cpu")

    def test_dual_head_validation_logs_bdd100k_metrics(self) -> None:
        output = self.root / "run"
        common = ["--task", "both", "--num-workers", "0",
                  "--batch-size", "2", "--data-root", str(self.root)]
        log = StringIO()
        with patch.object(torch.accelerator, "current_accelerator", return_value=None), redirect_stdout(log):
            main(["train", *common, "--max-epochs", "1", "--save-dir", str(output),
                  "--tensorboard", str(output / "events"), "--no-ema"])
        self.assertIn("BDD100K Drivable Area:", log.getvalue())
        self.assertIn("BDD100K Lane Line:", log.getvalue())

        from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

        events = EventAccumulator(str(output / "events")).Reload()
        for tag in ("Validation/Loss", "Validation/DA_mIoU",
                    "Validation/LL_IoU", "Validation/LL_Accuracy"):
            scalars = events.Scalars(tag)
            self.assertEqual([event.step for event in scalars], [1])
            self.assertTrue(torch.isfinite(torch.tensor(scalars[0].value)))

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
                prepare_cuda_batch(batch, device, self.hyp, training)  # Warm up before the sync check.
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
