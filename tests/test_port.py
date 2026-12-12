import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

import torch
from torch import Tensor, nn
from torchvision.io import write_jpeg, write_png

from twinlitenetng.cli import main
from twinlitenetng.data import BDD100K, augment_hsv
from twinlitenetng.engine import load_model, segmentation_metrics
from twinlitenetng.images import letterbox, read_photo
from twinlitenetng.inference import infer, overlay, photo_paths
from twinlitenetng.model import SingleLiteNetPlus, TwinLiteNetPlus
from twinlitenetng.model_config import MODEL_CONFIGS
from twinlitenetng.settings import Hyperparameters


class BothForeground(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.param = nn.Parameter(torch.tensor(0.0))

    def forward(self, image: Tensor) -> tuple[Tensor, Tensor]:
        logits = torch.cat((torch.zeros_like(image[:, :1]), torch.ones_like(image[:, :1])), dim=1)
        return logits, logits


class PortTests(unittest.TestCase):
    def test_model_variants_use_silu(self) -> None:
        for model_type in (SingleLiteNetPlus, TwinLiteNetPlus):
            for config in MODEL_CONFIGS:
                with self.subTest(model=model_type.__name__, config=config):
                    modules = tuple(model_type(config).modules())
                    self.assertTrue(any(isinstance(module, nn.SiLU) for module in modules))
                    self.assertFalse(any(isinstance(module, nn.PReLU) for module in modules))

    def test_muon_variant_forward_and_optimizer_step(self) -> None:
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        for model_type, head_count in ((SingleLiteNetPlus, 1), (TwinLiteNetPlus, 2)):
            with self.subTest(model=model_type.__name__), torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(0)
                image = torch.randn(2, 3, 64, 96)
                model = model_type("muon-nano")
                matrices = [p for p in model.parameters() if p.ndim == 2]
                other_params = [p for p in model.parameters() if p.ndim != 2]
                muon = torch.optim.Muon(matrices, weight_decay=0, adjust_lr_fn="match_rms_adamw")
                adamw = torch.optim.AdamW(other_params, weight_decay=0)
                output = model(image)
                if head_count == 1:
                    self.assertIsInstance(output, Tensor)
                    outputs = (output,)
                else:
                    self.assertIsInstance(output, tuple)
                    outputs = output
                self.assertEqual(len(outputs), head_count)
                for logits in outputs:
                    self.assertEqual(logits.shape, (2, 2, 64, 96))
                    self.assertTrue(torch.isfinite(logits).all())

                tracked_matrices = {
                    f"encoder.{name}": p for name, p in model.encoder.named_parameters() if p.ndim == 2
                }
                self.assertGreaterEqual(len(tracked_matrices), 4)
                decoder_names = ("decoder",) if head_count == 1 else ("decoder_da", "decoder_ll")
                for decoder in decoder_names:
                    for block in ("coarse", "fine"):
                        path = f"{decoder}.{block}"
                        weights = {
                            f"{path}.{name}": p
                            for name, p in model.get_submodule(path).named_parameters() if p.ndim == 2
                        }
                        self.assertTrue(weights, f"{path} has no hidden Muon matrices")
                        tracked_matrices.update(weights)
                before_muon = {name: p.detach().clone() for name, p in tracked_matrices.items()}
                before_adamw = [p.detach().clone() for p in other_params]

                sum(logits.square().mean() for logits in outputs).backward()
                muon.step()
                adamw.step()

                for name, param in tracked_matrices.items():
                    self.assertIn("momentum_buffer", muon.state.get(param, {}), name)
                    self.assertTrue(torch.isfinite(param).all(), name)
                    self.assertFalse(torch.equal(before_muon[name], param), name)
                self.assertTrue(all(torch.isfinite(p).all() for p in other_params))
                self.assertTrue(any(
                    "exp_avg" in adamw.state.get(new, {}) and not torch.equal(old, new)
                    for old, new in zip(before_adamw, other_params, strict=True)
                ))

    def test_letterbox_and_overlay_with_asymmetric_padding(self) -> None:
        image = torch.zeros(3, 5, 9, dtype=torch.uint8)
        padded, crop = letterbox(image, 32)
        self.assertEqual(padded.shape, (3, 32, 32))
        self.assertEqual(padded[:, crop[0], crop[1]].shape, (3, 18, 32))
        tall, odd_crop = letterbox(torch.zeros(3, 6, 11, dtype=torch.uint8), 63)
        self.assertEqual(tall.shape, (3, 64, 64))
        self.assertEqual(tall[:, odd_crop[0], odd_crop[1]].shape, (3, 34, 63))
        result = overlay(BothForeground(), image, 63, "both")
        self.assertEqual(result.shape, image.shape)
        self.assertTrue(torch.all(result[0] == 127))
        self.assertTrue(torch.all(result[1:] == 0))

    def test_missing_foreground_is_zero_in_metrics(self) -> None:
        labels = torch.zeros(10, dtype=torch.long)
        torch.testing.assert_close(
            segmentation_metrics(labels, labels, balanced=True),
            torch.tensor([0.5, 0.0, 0.5], dtype=torch.float64),
        )

    def test_hsv_without_jitter_preserves_rgb(self) -> None:
        image = torch.randint(0, 256, (3, 11, 17), dtype=torch.uint8)
        torch.testing.assert_close(image, augment_hsv(image, Hyperparameters(hgain=0, sgain=0, vgain=0)))

    def test_video_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "video and webcam inputs are not supported"):
            photo_paths("inference/videos/1.mp4")

    def test_inference_does_not_overwrite_source_photos(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "frame.webp").touch()
            photo = root / "frame.webp.png"
            photo.write_bytes(b"original")
            with self.assertRaisesRegex(ValueError, "overwrite a source photo"):
                infer(BothForeground(), str(root), root, 64, "both")
            self.assertEqual(photo.read_bytes(), b"original")

    def test_validation_preserves_native_resolution_mask(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            photos = root / "images" / "val"
            labels = root / "lane_line_annotations" / "val"
            photos.mkdir(parents=True)
            labels.mkdir(parents=True)
            write_jpeg(torch.zeros(3, 720, 1280, dtype=torch.uint8), str(photos / "photo.jpg"))
            mask = torch.zeros(1, 360, 640, dtype=torch.uint8)
            mask[:, :, 320] = 255
            write_png(mask, str(labels / "photo.png"))
            _, _, (target,) = BDD100K(root, "val", "LL", Hyperparameters())[0]
            torch.testing.assert_close(target[1].bool(), mask[0].bool())

    def test_training_evaluation_and_inference_on_cpu(self) -> None:
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        self.addCleanup(torch.set_num_threads, old_threads)
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            root = Path(temp)
            image = torch.randint(0, 256, (3, 36, 64), dtype=torch.uint8)
            mask = torch.zeros((1, 36, 64), dtype=torch.uint8)
            mask[:, :, :10] = 1
            mask[:, :, -10:] = 255
            for split in ("train", "val"):
                for folder in ("images", "drivable_area_annotations", "lane_line_annotations"):
                    (root / folder / split).mkdir(parents=True)
                write_jpeg(image, str(root / "images" / split / "photo.jpg"))
                write_png(mask, str(root / "drivable_area_annotations" / split / "photo.png"))
                write_png(mask.flip(-1), str(root / "lane_line_annotations" / split / "photo.png"))
            _, photo, (da, ll) = BDD100K(root, "val", "both", Hyperparameters())[0]
            self.assertEqual(photo.shape, (3, 384, 640))
            self.assertTrue(torch.all(photo[:, :12] == 114))
            self.assertEqual(da.shape, (2, 360, 640))
            self.assertEqual(da[1, 0, 0].item(), 0)
            self.assertEqual(da[1, 0, -1].item(), 1)
            torch.testing.assert_close(da, ll.flip(-1))

            hyp = root / "hyp.toml"
            hyp.write_text("\n".join([
                "prob_perspective = 1", "prob_hsv = 1", "prob_flip = 1", "prob_bilateral = 1",
                "prob_gaussian = 1", "prob_crop = 1", "width_crop = 48", "height_crop = 27",
            ]))
            common = ["--data-root", temp, "--device", "cpu", "--num-workers", "0", "--batch-size", "1"]
            out = root / "models"
            for task, config in (("both", "nano"), ("LL", "nano"), ("both", "muon-nano")):
                model_dir = out / config / task
                main(["train", *common, "--task", task, "--config", config, "--max-epochs", "1",
                      "--save-dir", str(model_dir), "--hyp", str(hyp), "--ema"])
                weight = model_dir / "model_0.pth"
                self.assertTrue(weight.is_file())
                fusion = ["--fuse"] if config.startswith("muon-") else []
                main(["eval", *common, "--task", task, "--config", config, "--weight", str(weight), *fusion])
                photos = root / "overlays" / config / task
                main(["infer", *fusion, "--device", "cpu", "--task", task, "--config", config, "--weight", str(weight),
                      "--img-size", "63", "--source", str(root / "images" / "val"), "--save-dir", str(photos)])
                self.assertEqual(read_photo(photos / "photo.jpg").shape, (3, 720, 1280))
            model_dir = out / "muon-nano" / "both"
            checkpoint_path = model_dir / "checkpoint.pth.tar"
            resume_hyp = root / "resume-hyp.toml"
            resume_hyp.write_text(hyp.read_text() + "\nmuon_momentum = 0.8\n")
            main(["train", *common, "--config", "muon-nano", "--max-epochs", "2", "--ema",
                  "--save-dir", str(model_dir), "--resume", str(checkpoint_path), "--hyp", str(resume_hyp)])
            checkpoint = torch.load(checkpoint_path, weights_only=True)
            self.assertEqual(checkpoint["epoch"], 2)
            self.assertEqual(checkpoint["updates"], 2)
            self.assertEqual(checkpoint["optimizers"].keys(), {"muon", "adamw"})
            self.assertEqual(checkpoint["optimizers"]["muon"]["param_groups"][0]["momentum"], 0.95)
            self.assertEqual(checkpoint["optimizers"]["adamw"]["param_groups"][0]["betas"][0], 0.9)
            muon_state = checkpoint["optimizers"]["muon"]["state"].values()
            self.assertTrue(muon_state)
            self.assertTrue(all(state["momentum_buffer"].ndim == 2 for state in muon_state))
            adamw_state = checkpoint["optimizers"]["adamw"]["state"].values()
            self.assertTrue(adamw_state)
            self.assertTrue(all(state["exp_avg"].ndim != 2 for state in adamw_state))
            self.assertTrue(all(state["step"].item() == 2 for state in adamw_state))
            model = load_model("muon-nano", "both", checkpoint_path, torch.device("cpu"), False)
            self.assertEqual(len(muon_state), sum(p.ndim == 2 for p in model.parameters()))
            torch.testing.assert_close(model.state_dict(), checkpoint["ema_state_dict"])
