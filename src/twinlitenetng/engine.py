import math
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import BDD100K, PAD_ROWS
from .losses import SegmentationLoss
from .model import SingleLiteNetPlus, TwinLiteNetPlus
from .settings import Hyperparameters, TaskSelection, selected_tasks


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    return device


def create_model(config: str, task: TaskSelection, device: torch.device) -> nn.Module:
    model = TwinLiteNetPlus(config) if task == "both" else SingleLiteNetPlus(config, directional=task == "LL")
    return model.to(device)


def load_model(
    config: str, task: TaskSelection, weight: Path, device: torch.device, half: bool, *, fuse: bool = False,
) -> nn.Module:
    if half and device.type != "cuda":
        raise ValueError("--half requires a CUDA device")
    model = create_model(config, task, device)
    state = torch.load(weight, map_location="cpu", weights_only=True)
    model.load_state_dict(state.get("ema_state_dict") or state.get("state_dict", state))
    model.eval()
    if fuse:
        from .deploy import fuse_for_inference

        # Fold running statistics in FP32 before rounding weights to FP16.
        model = fuse_for_inference(model)
    return model.half() if half else model


def as_heads(output: Tensor | tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    return (output,) if isinstance(output, Tensor) else output


def prepare_input(image: Tensor, model: nn.Module) -> Tensor:
    param = next(model.parameters())
    return image.to(device=param.device, dtype=param.dtype, non_blocking=True).div_(255)


@dataclass(frozen=True, slots=True)
class DataOptions:
    root: Path
    batch_size: int
    workers: int
    task: TaskSelection
    verbose: bool

    def loader(self, split: str, hyp: Hyperparameters, device: torch.device) -> DataLoader:
        return DataLoader(
            BDD100K(self.root, split, self.task, hyp),
            batch_size=self.batch_size,
            shuffle=split == "train",
            num_workers=self.workers,
            pin_memory=device.type == "cuda",
        )


@dataclass(frozen=True, slots=True)
class TrainingOptions:
    config: str
    data: DataOptions
    device: torch.device
    epochs: int
    save_dir: Path
    resume: Path | None
    ema: bool


class ModelEMA:
    def __init__(self, model: nn.Module) -> None:
        self.model = deepcopy(model).eval().requires_grad_(False)
        self.updates = 0

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        self.updates += 1
        decay = 0.9999 * (1 - math.exp(-self.updates / 2000))
        current = model.state_dict()
        for key, value in self.model.state_dict().items():
            if value.is_floating_point():
                value.mul_(decay).add_(current[key], alpha=1 - decay)


def segmentation_metrics(prediction: Tensor, target: Tensor, balanced: bool) -> Tensor:
    counts = torch.bincount((2 * target + prediction).flatten(), minlength=4).double().reshape(2, 2)
    hits = counts.diag()
    actual = counts.sum(dim=1)
    iou = hits / (actual + counts.sum(dim=0) - hits).clamp_min(1)
    accuracy = (hits / actual.clamp_min(1)).mean() if balanced else hits.sum() / actual.sum().clamp_min(1)
    return torch.stack((accuracy, iou[1], iou.mean()))


@torch.inference_mode()
def evaluate(model: nn.Module, loader: DataLoader, task: TaskSelection, verbose: bool) -> None:
    model.eval()
    tasks = selected_tasks(task)
    # Keep the original batch-weighted metrics so evaluation remains comparable.
    totals = torch.zeros(len(tasks), 3, dtype=torch.float64)
    seen = 0
    for _, images, targets in tqdm(loader, disable=not verbose, desc="Evaluating"):
        predictions = as_heads(model(prepare_input(images, model)))
        count = images.shape[0]
        for i, (head, prediction, target) in enumerate(zip(tasks, predictions, targets, strict=True)):
            predicted = prediction[:, :, PAD_ROWS:-PAD_ROWS].argmax(dim=1).cpu()
            metrics = segmentation_metrics(predicted, target.argmax(dim=1), balanced=head == "LL" or task != "both")
            totals[i] += count * metrics
        seen += count
    for head, (accuracy, iou, miou) in zip(tasks, (totals / seen).tolist(), strict=True):
        if head == "DA":
            print(f"Drivable Area: mIoU({miou:.3f})")
        else:
            print(f"Lane Line: Acc({accuracy:.3f}) IoU({iou:.3f})")


def train(options: TrainingOptions, hyp: Hyperparameters) -> None:
    data, device = options.data, options.device
    model = create_model(options.config, data.task, device)
    total_params = sum(p.numel() for p in model.parameters())
    train_loader = data.loader("train", hyp, device)
    val_loader = data.loader("val", hyp, device)
    criterion = SegmentationLoss(hyp, data.task)
    matrices, other_params = [], []
    for param in model.parameters():
        (matrices if param.ndim == 2 else other_params).append(param)
    muon_params = sum(p.numel() for p in matrices)
    print(f"Total network parameters: {total_params:,} | Muon: {muon_params:,} ({muon_params / total_params:.1%})")
    optimizers = {
        "muon": torch.optim.Muon(
            matrices, lr=hyp.lr, momentum=hyp.muon_momentum, weight_decay=hyp.weight_decay,
            adjust_lr_fn="match_rms_adamw",
        ),
        "adamw": torch.optim.AdamW(
            other_params, lr=hyp.lr, betas=(hyp.momentum, 0.999), eps=hyp.eps, weight_decay=hyp.weight_decay,
        ),
    }
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ema = ModelEMA(model) if options.ema else None
    start_epoch = 0
    if options.resume is not None:
        checkpoint = torch.load(options.resume, map_location="cpu", weights_only=True)
        if not {"epoch", "state_dict"} <= checkpoint.keys() or not ("optimizers" in checkpoint or "optimizer" in checkpoint):
            raise ValueError("--resume requires a training checkpoint, not a model weight file")
        start_epoch = checkpoint["epoch"]
        model.load_state_dict(checkpoint["state_dict"])
        if "optimizers" in checkpoint:
            for name, optimizer in optimizers.items():
                optimizer.load_state_dict(checkpoint["optimizers"][name])
            if scaler.is_enabled() and checkpoint.get("scaler"):
                scaler.load_state_dict(checkpoint["scaler"])
        else:
            print("Legacy AdamW checkpoint: resuming with fresh Muon and AdamW optimizer states.")
        if ema is not None:
            ema.model.load_state_dict(checkpoint.get("ema_state_dict") or checkpoint["state_dict"])
            ema.updates = checkpoint.get("updates") or 0
    if start_epoch >= options.epochs:
        raise ValueError("--max-epochs must exceed the checkpoint's completed epoch count")
    options.save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(start_epoch, options.epochs):
        lr = round(hyp.lr * (1 - epoch / options.epochs) ** 1.5, 8)
        for optimizer in optimizers.values():
            for group in optimizer.param_groups:
                group["lr"] = lr
        print(f"Epoch {epoch + 1}/{options.epochs} | Learning rate: {lr:g}")
        model.train()
        with tqdm(train_loader, disable=not data.verbose, desc="Training") as batches:
            for _, images, targets in batches:
                for optimizer in optimizers.values():
                    optimizer.zero_grad()
                output = as_heads(model(prepare_input(images, model)))
                labels = tuple(target.to(device, non_blocking=True) for target in targets)
                focal, tversky = criterion(output, labels)
                loss = focal + tversky
                scaler.scale(loss).backward()
                for optimizer in optimizers.values():
                    scaler.step(optimizer)
                scaler.update()
                if ema is not None:
                    ema.update(model)
                if data.verbose:
                    batches.set_postfix(focal=focal.item(), tversky=tversky.item(), loss=loss.item())

        export_model = ema.model if ema is not None else model
        evaluate(export_model, val_loader, data.task, data.verbose)
        torch.save(export_model.state_dict(), options.save_dir / f"model_{epoch}.pth")
        torch.save({
            "epoch": epoch + 1,
            "state_dict": model.state_dict(),
            "ema_state_dict": ema.model.state_dict() if ema is not None else None,
            "updates": ema.updates if ema is not None else None,
            "optimizers": {name: optimizer.state_dict() for name, optimizer in optimizers.items()},
            "scaler": scaler.state_dict(),
            "lr": lr,
        }, options.save_dir / "checkpoint.pth.tar")
