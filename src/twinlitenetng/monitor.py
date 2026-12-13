from collections.abc import Iterable
from pathlib import Path
from time import perf_counter

import torch
from torch import Tensor

from .data import PAD_ROWS
from .settings import TaskSelection, selected_tasks


class TrainingMonitor:
    """Log batch-weighted training windows and per-epoch validation to TensorBoard."""

    def __init__(self, log_dir: Path, interval: int, device: torch.device, task: TaskSelection, step: int = 0) -> None:
        if interval < 1:
            raise ValueError("interval must be positive")
        from torch.utils.tensorboard import SummaryWriter

        self.step = step
        self._interval = interval
        self._device = device
        self._heads = selected_tasks(task)
        self._losses = torch.empty((interval, 3), dtype=torch.float32, device=device)
        self._batch_sizes: list[int] = []
        self._samples: dict[str, tuple[list[Tensor], list[Tensor], Tensor, Tensor]] = {}
        self._epoch = 0
        self._lr = 0.0
        self._started = perf_counter()
        self._writer = SummaryWriter(str(log_dir))

    def start_epoch(self, epoch: int, lr: float) -> None:
        self._epoch = epoch
        self._lr = lr
        self._started = perf_counter()

    def _l2(self, tensors: Iterable[Tensor]) -> Tensor:
        norms = [tensor.norm(dtype=torch.float32) for tensor in tensors]
        return torch.stack(norms).norm() if norms else self._losses.new_zeros(())

    @property
    def sample_update(self) -> bool:
        return (self.step + 1) % self._interval == 0

    @torch.no_grad()
    def before_update(self, muon_params: list[Tensor], adamw_params: list[Tensor]) -> None:
        for name, params in (("muon", muon_params), ("adamw", adamw_params)):
            grads = [param.grad for param in params if param.grad is not None]
            nonfinite = sum((~grad.isfinite()).sum() for grad in grads) if grads else self._losses.new_zeros(())
            self._samples[name] = (params, [param.clone() for param in params], self._l2(grads), nonfinite)

    @torch.no_grad()
    def after_update(self, focal: Tensor, tversky: Tensor, loss: Tensor, batch_size: int) -> None:
        # Copy into monitor-owned storage before the next CUDA graph replay.
        torch.stack((loss.detach(), focal.detach(), tversky.detach()), out=self._losses[len(self._batch_sizes)])
        self._batch_sizes.append(batch_size)
        self.step += 1
        if self.step % self._interval == 0:
            self._flush_window()

    @torch.no_grad()
    def _flush_window(self) -> None:
        count = len(self._batch_sizes)
        if count == 0:
            return

        sampled = {}
        for name, (params, before, grad_norm, nonfinite) in self._samples.items():
            weight_norm = self._l2(before)
            update_norm = self._l2(param - old for param, old in zip(params, before, strict=True))
            sampled[name] = torch.stack((grad_norm, nonfinite, weight_norm, update_norm))
        self._samples.clear()

        losses = self._losses[:count].cpu().double()
        elapsed = max(perf_counter() - self._started, 1e-12)
        images = sum(self._batch_sizes)
        weights = torch.tensor(self._batch_sizes, dtype=losses.dtype, device=losses.device)[:, None] / images
        means = (losses * weights).sum(dim=0)
        stds = ((losses - means).square() * weights).sum(dim=0).sqrt()
        scalars = {
            "train/epoch": self._epoch,
            "train/lr": self._lr,
            "train/images_per_sec": images / elapsed,
            "train/step_time_ms": 1000 * elapsed / count,
        }
        for name, mean, std in zip(("loss", "focal", "tversky"), means.tolist(), stds.tolist(), strict=True):
            scalars[f"train/{name}_mean"] = mean
            scalars[f"train/{name}_std"] = std
            scalars[f"train/{name}_cv"] = std / max(abs(mean), 1e-12)
        for name, stats in sampled.items():
            grad_norm, nonfinite, weight_norm, update_norm = stats.tolist()
            prefix = f"optim/{name}"
            scalars[f"{prefix}/grad_norm"] = grad_norm
            scalars[f"{prefix}/grad_nonfinite"] = nonfinite
            scalars[f"{prefix}/weight_norm"] = weight_norm
            scalars[f"{prefix}/update_norm"] = update_norm
            scalars[f"{prefix}/update_to_weight_ratio"] = update_norm / max(weight_norm, 1e-12)
        if self._device.type == "cuda":
            scalars["train/vram_allocated_mib"] = torch.cuda.memory_allocated(self._device) / 2**20
            scalars["train/vram_reserved_mib"] = torch.cuda.memory_reserved(self._device) / 2**20
        for tag, value in scalars.items():
            self._writer.add_scalar(tag, value, self.step)
        self._batch_sizes.clear()
        self._started = perf_counter()

    def end_epoch(self) -> None:
        self._flush_window()

    def validation(self, metrics: dict[str, Tensor]) -> None:
        if metrics:
            for tag, value in zip(metrics, torch.stack(tuple(metrics.values())).tolist(), strict=True):
                self._writer.add_scalar(tag, value, self.step)
        self._writer.flush()

    @torch.no_grad()
    def images(self, images: Tensor, outputs: tuple, targets: tuple) -> None:
        # The input and logits have vertical padding; the labels do not.
        limit = 4
        rgb = images[:limit, :, PAD_ROWS:-PAD_ROWS].cpu()
        self._writer.add_images("Validation/Input", rgb, self.step)
        for head, output, target in zip(self._heads, outputs, targets, strict=True):
            predicted = output[:limit, :, PAD_ROWS:-PAD_ROWS].argmax(dim=1, keepdim=True)
            actual = target[:limit].argmax(dim=1, keepdim=True)
            for name, mask in (("Prediction", predicted), ("Target", actual)):
                self._writer.add_images(f"Validation/{head}_{name}", mask.to(torch.uint8).mul_(255).cpu(), self.step)

    def close(self) -> None:
        self._writer.close()
