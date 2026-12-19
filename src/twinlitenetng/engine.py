import math
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from time import time_ns
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import BDD100K, PAD_ROWS
from .losses import SegmentationLoss
from .model import SingleLiteNetPlus, TwinLiteNetPlus
from .settings import Hyperparameters, TaskSelection, selected_tasks


if TYPE_CHECKING:
    from .monitor import TrainingMonitor


def resolve_device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but is not available")
    return device


def create_model(config: str, task: TaskSelection, device: torch.device) -> nn.Module:
    if task == "both":
        model = TwinLiteNetPlus(config)
    else:
        model = SingleLiteNetPlus(config, directional=task == "LL")
    return model.to(device)


def load_model(
    config: str, task: TaskSelection, weight: Path, device: torch.device, half: bool, *, fuse: bool = False,
) -> nn.Module:
    if half and device.type != "cuda":
        raise ValueError("--half requires a CUDA device")
    state = torch.load(weight, map_location="cpu", weights_only=True)
    weights = state.get("ema_state_dict") or state.get("state_dict", state)
    model = create_model(config, task, device)
    model.load_state_dict(weights)
    model.eval()
    if fuse:
        from .deploy import fuse_for_inference

        # Fold residuals in FP32 before rounding weights to FP16.
        model = fuse_for_inference(model)
    return model.half() if half else model


def as_heads(output: Tensor | tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    return (output,) if isinstance(output, Tensor) else output


def prepare_input(image: Tensor, model: nn.Module) -> Tensor:
    param = next(model.parameters())
    return image.to(device=param.device, dtype=param.dtype, non_blocking=True).div_(255)


class CUDABatches(DataLoader):
    """Workers decode on CPU; only the main process creates CUDA tensors."""

    def __init__(self, dataset, device: torch.device, hyp: Hyperparameters, training: bool, **kwargs) -> None:
        super().__init__(dataset, **kwargs)
        self.device, self.hyp, self.training = device, hyp, training

    def __iter__(self):
        from .data import prepare_cuda_batch

        for batch in super().__iter__():
            yield prepare_cuda_batch(batch, self.device, self.hyp, self.training)


@dataclass(frozen=True, slots=True)
class DataOptions:
    root: Path
    batch_size: int
    workers: int
    task: TaskSelection
    verbose: bool

    def loader(self, split: str, hyp: Hyperparameters, device: torch.device, *, cuda_transforms: bool = False) -> DataLoader:
        if cuda_transforms:
            from .data import RawBDD100K, collate_raw

            return CUDABatches(
                RawBDD100K(self.root, split, self.task, hyp), device, hyp, split == "train",
                batch_size=self.batch_size, shuffle=split == "train", num_workers=self.workers,
                pin_memory=True, collate_fn=collate_raw,
            )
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
    ema: bool = True
    compile: bool | None = None
    tensorboard: Path | bool = True
    log_interval: int = 100
    mega: bool = False


class ModelEMA:
    def __init__(self, model: nn.Module, *, compile: bool = False) -> None:
        self.model = deepcopy(model).eval().requires_grad_(False)
        # state_dict tensors share storage with the modules, including running stats.
        current = model.state_dict()
        pairs = [(value, current[key]) for key, value in self.model.state_dict().items() if value.is_floating_point()]
        self.averages, self.sources = zip(*pairs, strict=True)
        self.updates = torch.zeros((), dtype=torch.int64, device=self.averages[0].device) if compile else 0

    @torch.no_grad()
    def update(self) -> None:
        if isinstance(self.updates, Tensor):
            from .training import update_ema

            update_ema(self.averages, self.sources, self.updates)
            return
        self.updates += 1
        decay = 0.9999 * (1 - math.exp(-self.updates / 2000))
        torch._foreach_mul_(self.averages, decay)
        torch._foreach_add_(self.averages, self.sources, alpha=1 - decay)


def segmentation_metrics(prediction: Tensor, target: Tensor, balanced: bool) -> Tensor:
    # Unlike CUDA bincount, a fixed-size confusion matrix needs no host size query.
    positive = target.sum()
    predicted = prediction.sum()
    true_positive = (target * prediction).sum()
    counts = torch.stack((
        target.numel() - positive - predicted + true_positive, predicted - true_positive,
        positive - true_positive, true_positive,
    )).double().reshape(2, 2)
    hits = counts.diag()
    actual = counts.sum(dim=1)
    iou = hits / (actual + counts.sum(dim=0) - hits).clamp_min(1)
    accuracy = (hits / actual.clamp_min(1)).mean() if balanced else hits.sum() / actual.sum().clamp_min(1)
    return torch.stack((accuracy, iou[1], iou.mean()))


@torch.inference_mode()
def evaluate(
    model: nn.Module, loader: DataLoader, task: TaskSelection, verbose: bool, *,
    monitor: TrainingMonitor | None = None, criterion: SegmentationLoss | None = None,
) -> None:
    model.eval()
    tasks = selected_tasks(task)
    # Keep the original batch-weighted metrics so evaluation remains comparable.
    device = next(model.parameters()).device
    totals = torch.zeros(len(tasks), 3, dtype=torch.float64, device=device)
    loss_total = totals.new_zeros(()) if monitor is not None else None
    seen = 0
    for _, images, targets in tqdm(loader, disable=not verbose, desc="Evaluating"):
        predictions = as_heads(model(prepare_input(images, model)))
        count = images.shape[0]
        labels = tuple(target.to(device, non_blocking=True) for target in targets)
        if monitor is not None:
            assert criterion is not None and loss_total is not None
            focal, tversky = criterion(predictions, labels)
            loss_total.add_(focal + tversky, alpha=count)
            if seen == 0:
                monitor.images(images, predictions, labels)
        for i, (head, prediction, target) in enumerate(zip(tasks, predictions, labels, strict=True)):
            predicted = prediction[:, :, PAD_ROWS:-PAD_ROWS].argmax(dim=1)
            actual = target.argmax(dim=1)
            metrics = segmentation_metrics(predicted, actual, balanced=head == "LL" or task != "both")
            totals[i] += count * metrics
        seen += count
    means = totals / seen
    if monitor is not None and loss_total is not None:
        metrics = {"Validation/Loss": loss_total / seen}
        for head, (accuracy, iou, miou) in zip(tasks, means, strict=True):
            if head == "DA":
                metrics["Validation/DA_mIoU"] = miou
            else:
                metrics.update({"Validation/LL_Accuracy": accuracy, "Validation/LL_IoU": iou})
        monitor.validation(metrics)
    for head, (accuracy, iou, miou) in zip(tasks, means.tolist(), strict=True):
        if head == "DA":
            print(f"Drivable Area: mIoU({miou:.3f})")
        else:
            print(f"Lane Line: Acc({accuracy:.3f}) IoU({iou:.3f})")


def train(options: TrainingOptions, hyp: Hyperparameters) -> None:
    if options.mega:
        from .mega import validate

        validate(options.config, options.data.task, options.device, compile=options.compile, hyp=hyp)
        if not 1 <= options.data.batch_size <= 64:
            raise ValueError("--mega requires --batch-size between 1 and 64")
    elif options.compile is None:
        options = replace(options, compile=options.device.type == "cuda")
    with ExitStack() as stack:
        _train(options, hyp, stack)


def _train(options: TrainingOptions, hyp: Hyperparameters, stack: ExitStack) -> None:
    data, device = options.data, options.device
    if options.compile and device.type != "cuda":
        raise ValueError("train --compile requires a CUDA device")
    checkpoint = None
    if options.resume is not None:
        checkpoint = torch.load(options.resume, map_location="cpu", weights_only=True)
        if not {"epoch", "state_dict", "optimizers"} <= checkpoint.keys():
            raise ValueError("--resume requires a training checkpoint with Muon and AdamW optimizer states")
        if checkpoint.get("muon_layout", "kernel_rows_v1") != "kernel_rows_v1":
            raise ValueError("--resume requires the kernel_rows_v1 Muon parameter layout")
    model = create_model(options.config, data.task, device)
    total_params = sum(p.numel() for p in model.parameters())
    # With --mega, None keeps GPU preprocessing; --no-compile opts out of it.
    cuda_transforms = options.compile is not False
    train_loader = data.loader("train", hyp, device, cuda_transforms=cuda_transforms)
    val_loader = data.loader("val", hyp, device, cuda_transforms=cuda_transforms)
    from .training import CompiledMuon, MatrixMuon, TrainingObjective, split_parameters

    criterion = SegmentationLoss(hyp, data.task).to(device)
    objective = TrainingObjective(model, criterion)
    full_objective = torch.compile(objective, mode="default", fullgraph=True, dynamic=False) if options.compile else objective
    full_batch = min(data.batch_size, len(train_loader.dataset))
    matrices, other_params = split_parameters(model)
    muon_params = sum(p.numel() for p in matrices)
    print(f"Total network parameters: {total_params:,} | Muon: {muon_params:,} ({muon_params / total_params:.1%})")
    muon_type = CompiledMuon if options.compile else MatrixMuon
    optimizers = {
        "muon": muon_type(
            matrices, lr=hyp.lr, momentum=hyp.muon_momentum, weight_decay=hyp.weight_decay,
            adjust_lr_fn="match_rms_adamw",
        ),
        "adamw": torch.optim.AdamW(
            other_params, lr=hyp.lr, betas=(hyp.momentum, 0.999), eps=hyp.eps, weight_decay=hyp.weight_decay,
            fused=True if options.compile else None,
        ),
    }
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and not options.mega)
    ema = ModelEMA(model, compile=options.compile) if options.ema else None
    start_epoch = 0
    if checkpoint is not None:
        start_epoch = checkpoint["epoch"]
        model.load_state_dict(checkpoint["state_dict"])
        for name, optimizer in optimizers.items():
            saved = checkpoint["optimizers"][name]
            if name == "adamw":
                # load_state_dict chooses the step tensor's device from this flag.
                for group in saved["param_groups"]:
                    group["fused"] = True if options.compile else None
            optimizer.load_state_dict(saved)
        if scaler.is_enabled() and checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        if ema is not None:
            ema.model.load_state_dict(checkpoint.get("ema_state_dict") or checkpoint["state_dict"])
            ema.updates += checkpoint.get("updates") or 0
    if start_epoch >= options.epochs:
        raise ValueError("--max-epochs must exceed the checkpoint's completed epoch count")
    mega = None
    if options.mega:
        from .mega import MegaInference, MegaTrainer

        mega = MegaTrainer(model, full_batch, optimizers)
        print("CUDA megakernel: FP32 Nano + BF16 Muon orthogonalization")
    global_step = checkpoint.get("global_step", start_epoch * len(train_loader)) if checkpoint else 0
    monitor = None
    run_id = checkpoint.get("tensorboard_run_id") if checkpoint else None
    if options.tensorboard:
        from .monitor import TrainingMonitor

        log_dir = options.tensorboard
        if log_dir is True:
            # Persist an ID, not a writable path supplied by a checkpoint.
            run_id = int(run_id) if run_id is not None else time_ns()
            log_dir = Path("runs") / f"{options.config}-{data.task}-{run_id}"
        monitor = TrainingMonitor(log_dir, options.log_interval, device, data.task, step=global_step)
        stack.callback(monitor.close)
        print(f"TensorBoard: {log_dir}")
    options.save_dir.mkdir(parents=True, exist_ok=True)

    # Keep one scalar address across epochs so Dynamo does not specialize on each LR.
    muon_lr = torch.tensor(hyp.lr, device=device) if options.compile else None

    for epoch in range(start_epoch, options.epochs):
        progress = epoch / max(1, options.epochs - 1)
        lr = hyp.lr * (1 + math.cos(math.pi * progress)) / 2
        if muon_lr is not None:
            muon_lr.fill_(lr)
        for name, optimizer in optimizers.items():
            for group in optimizer.param_groups:
                group["lr"] = muon_lr if name == "muon" and muon_lr is not None else lr
        print(f"Epoch {epoch + 1}/{options.epochs} | Learning rate: {lr:g}")
        model.train()
        if monitor is not None:
            monitor.start_epoch(epoch + 1, lr)
        with tqdm(train_loader, disable=not data.verbose, desc="Training") as batches:
            for _, images, targets in batches:
                images = images.to(device, non_blocking=True)
                labels = tuple(target.to(device, non_blocking=True) for target in targets)
                if mega is not None:
                    focal, tversky, loss = mega.train_batch(images, labels, lr, monitor)
                else:
                    # Avoid specializing a second graph for the short final batch.
                    compute = full_objective if images.shape[0] == full_batch else objective
                    focal, tversky, loss = compute(images, labels)
                    scaler.scale(loss).backward()
                    optimizers["muon"].prepare_grads()
                    if monitor is not None and monitor.sample_update:
                        for optimizer in optimizers.values():
                            scaler.unscale_(optimizer)
                        # Muon may reshape non-contiguous gradients into a separate buffer.
                        monitor.before_update(optimizers["muon"].param_groups[0]["params"], other_params)
                    for optimizer in optimizers.values():
                        scaler.step(optimizer)
                    scaler.update()
                if ema is not None:
                    ema.update()
                global_step += 1
                if monitor is not None:
                    monitor.after_update(focal, tversky, loss, images.shape[0])
                if data.verbose:
                    batches.set_postfix(focal=focal.item(), tversky=tversky.item(), loss=loss.item())
                # Release gradients and batch tensors before the next batch or validation.
                for optimizer in optimizers.values():
                    optimizer.zero_grad(set_to_none=True)
                del images, targets, labels, focal, tversky, loss

        if monitor is not None:
            monitor.end_epoch()
        export_model = ema.model if ema is not None else model
        if mega is not None:
            mega.finish_epoch()
        evaluate(MegaInference(export_model, library=mega.library) if mega is not None else export_model,
                 val_loader, data.task, data.verbose, monitor=monitor, criterion=criterion)
        torch.save(export_model.state_dict(), options.save_dir / f"model_{epoch}.pth")
        torch.save({
            "epoch": epoch + 1,
            "global_step": global_step,
            "tensorboard_run_id": run_id,
            "state_dict": model.state_dict(),
            "ema_state_dict": ema.model.state_dict() if ema is not None else None,
            "updates": int(ema.updates) if ema is not None else None,
            "muon_layout": "kernel_rows_v1",
            "optimizers": mega.state_dicts() if mega is not None else {
                name: optimizer.state_dict() for name, optimizer in optimizers.items()
            },
            "scaler": scaler.state_dict(),
            "lr": lr,
        }, options.save_dir / "checkpoint.pth.tar")
