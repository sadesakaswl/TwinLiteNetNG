import math
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from time import time_ns
from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm

from .data import BDD100K, IDDRoad, PAD_ROWS, LaneNegatives, RawBDD100K, collate_raw, prepare_cuda_batch
from .model import SingleLiteNetPlus, TwinLiteNetPlus
from .settings import Hyperparameters, TaskSelection, selected_tasks
from .training import SegmentationLoss, TrainingObjective, update_ema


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
        model = SingleLiteNetPlus(config)
    return model.to(device)


def load_model(
    config: str, task: TaskSelection, weight: Path, device: torch.device, half: bool,
) -> nn.Module:
    if half and device.type != "cuda":
        raise ValueError("--half requires a CUDA device")
    state = torch.load(weight, map_location="cpu", weights_only=True)
    weights = state.get("ema_state_dict") or state.get("state_dict", state)
    model = create_model(config, task, device)
    model.load_state_dict(weights)
    model.eval()
    return model.half() if half else model


def as_heads(output: Tensor | tuple[Tensor, ...]) -> tuple[Tensor, ...]:
    return (output,) if isinstance(output, Tensor) else output


def prepare_input(image: Tensor, model: nn.Module) -> Tensor:
    param = next(model.parameters())
    return image.to(device=param.device, dtype=param.dtype, non_blocking=True).div_(255)


class CUDABatches(DataLoader):
    """Workers decode on CPU; only the main process creates CUDA tensors."""

    def __init__(self, dataset: RawBDD100K, device: torch.device, **kwargs) -> None:
        super().__init__(dataset, **kwargs)
        self.device = device
        self.hyp, self.training = dataset.hyp, dataset.training

    def __iter__(self):
        full_batch = min(self.batch_size, len(self.dataset))
        for batch in super().__iter__():
            yield prepare_cuda_batch(batch, self.device, self.hyp, self.training, full_batch=full_batch)


@dataclass(frozen=True, slots=True)
class DataOptions:
    root: Path
    batch_size: int
    workers: int
    task: TaskSelection
    verbose: bool

    def loader(self, split: str, hyp: Hyperparameters, device: torch.device, *, cuda_transforms: bool = False) -> DataLoader:
        training = split == "train"
        dataset_type = RawBDD100K if cuda_transforms else BDD100K
        dataset = dataset_type(self.root, split, self.task, hyp)
        if cuda_transforms:
            return CUDABatches(
                dataset, device,
                batch_size=self.batch_size, shuffle=training, num_workers=self.workers,
                pin_memory=True, collate_fn=collate_raw,
            )
        return DataLoader(
            dataset, batch_size=self.batch_size, shuffle=training, num_workers=self.workers,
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
    ll_negatives: Path | None = None
    idd_root: Path | None = None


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


def _validation_batch(
    model: nn.Module, images: Tensor, labels: tuple[Tensor, ...], task: TaskSelection,
    criterion: SegmentationLoss | None,
) -> tuple[tuple[Tensor, ...], Tensor, Tensor | None]:
    predictions = as_heads(model(prepare_input(images, model)))
    loss = None
    if criterion is not None:
        focal, tversky = criterion(predictions, labels)
        loss = focal + tversky
    metrics = []
    for head, prediction, target in zip(selected_tasks(task), predictions, labels, strict=True):
        predicted = prediction[:, :, PAD_ROWS:-PAD_ROWS].argmax(dim=1)
        metrics.append(segmentation_metrics(predicted, target.argmax(dim=1), balanced=head == "LL" or task != "both"))
    return predictions, torch.stack(metrics), loss


_compiled_validation_batch = torch.compile(_validation_batch, mode="max-autotune", fullgraph=True, dynamic=False)


@torch.inference_mode()
def evaluate(
    model: nn.Module, loader: DataLoader, task: TaskSelection, verbose: bool, *,
    monitor: TrainingMonitor | None = None, criterion: SegmentationLoss | None = None, compile: bool = False,
) -> dict[str, Tensor]:
    model.eval()
    tasks = selected_tasks(task)
    # Keep the original batch-weighted metrics so evaluation remains comparable.
    device = next(model.parameters()).device
    totals = torch.zeros(len(tasks), 3, dtype=torch.float64, device=device)
    loss_total = totals.new_zeros(()) if monitor is not None else None
    seen = 0
    for _, images, targets in tqdm(loader, disable=not verbose, desc="Evaluating BDD100K"):
        count = images.shape[0]
        labels = tuple(target.to(device, non_blocking=True) for target in targets)
        compute = _compiled_validation_batch if compile and count == loader.batch_size else _validation_batch
        predictions, batch_metrics, loss = compute(model, images, labels, task, criterion if monitor is not None else None)
        totals.add_(batch_metrics, alpha=count)
        if loss_total is not None:
            assert monitor is not None and loss is not None
            loss_total.add_(loss, alpha=count)
            if seen == 0:
                monitor.images(images, predictions, labels)
        del predictions, batch_metrics, loss
        seen += count
    means = totals / seen
    metrics = {}
    if loss_total is not None:
        metrics["Validation/Loss"] = loss_total / seen
        for head, (accuracy, iou, miou) in zip(tasks, means, strict=True):
            if head == "DA":
                metrics["Validation/DA_mIoU"] = miou
            else:
                metrics.update({"Validation/LL_Accuracy": accuracy, "Validation/LL_IoU": iou})
    for head, (accuracy, iou, miou) in zip(tasks, means.tolist(), strict=True):
        if head == "DA":
            print(f"BDD100K Drivable Area: mIoU({miou:.3f})")
        else:
            print(f"BDD100K Lane Line: Acc({accuracy:.3f}) IoU({iou:.3f})")
    return metrics


def train(options: TrainingOptions, hyp: Hyperparameters) -> None:
    if options.compile is None:
        options = replace(options, compile=options.device.type == "cuda")
    torch.backends.cudnn.benchmark = True
    with ExitStack() as stack:
        _train(options, hyp, stack)


def _train(options: TrainingOptions, hyp: Hyperparameters, stack: ExitStack) -> None:
    data, device = options.data, options.device
    if options.compile and device.type != "cuda":
        raise ValueError("train --compile requires a CUDA device")
    checkpoint = None
    if options.resume is not None:
        checkpoint = torch.load(options.resume, map_location="cpu", weights_only=True)
        if not {"epoch", "state_dict", "optimizer"} <= checkpoint.keys():
            raise ValueError("--resume requires a training checkpoint with a single AdamW optimizer state")
    model = create_model(options.config, data.task, device)
    total_params = sum(p.numel() for p in model.parameters())
    train_loader = data.loader("train", hyp, device, cuda_transforms=options.compile)
    val_loader = data.loader("val", hyp, device, cuda_transforms=options.compile)
    idd_loader = None
    if options.idd_root is not None:
        if data.task == "LL":
            raise ValueError("--idd-root requires --task DA or both")
        roads = IDDRoad(options.idd_root, hyp)
        idd_loader = DataLoader(
            roads, sampler=RandomSampler(roads, num_samples=len(train_loader)),
            num_workers=min(data.workers, 2), pin_memory=device.type == "cuda",
        )
        print(f"IDD: {len(roads):,} training images, one extra DA-only sample per step")
    negative_loader = None
    if options.ll_negatives is not None:
        if data.task == "DA":
            raise ValueError("--ll-negatives requires --task LL or both")
        negatives = LaneNegatives(options.ll_negatives)
        sampler = RandomSampler(negatives, replacement=True, num_samples=len(train_loader))
        negative_loader = DataLoader(negatives, sampler=sampler, pin_memory=device.type == "cuda")
    criterion = SegmentationLoss(hyp, data.task).to(device)
    objective = TrainingObjective(model, criterion)
    full_batch = min(data.batch_size, len(train_loader.dataset))
    print(f"Total network parameters: {total_params:,}")
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=hyp.lr, betas=(hyp.momentum, 0.999), eps=hyp.eps,
        weight_decay=hyp.weight_decay, fused=True,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ema = ModelEMA(model, compile=options.compile) if options.ema else None
    start_epoch = 0
    if checkpoint is not None:
        start_epoch = checkpoint["epoch"]
        model.load_state_dict(checkpoint["state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        if scaler.is_enabled() and checkpoint.get("scaler"):
            scaler.load_state_dict(checkpoint["scaler"])
        if ema is not None:
            ema.model.load_state_dict(checkpoint.get("ema_state_dict") or checkpoint["state_dict"])
            ema.updates += checkpoint.get("updates") or 0
    if start_epoch >= options.epochs:
        raise ValueError("--max-epochs must exceed the checkpoint's completed epoch count")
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

    # The first eager backward allocates gradients outside CUDA graph storage.
    first_step = global_step

    for epoch in range(start_epoch, options.epochs):
        progress = epoch / max(1, options.epochs - 1)
        lr = hyp.lr * (1 + math.cos(math.pi * progress)) / 2
        for group in optimizer.param_groups:
            group["lr"] = lr
        print(f"Epoch {epoch + 1}/{options.epochs} | Learning rate: {lr:g}")
        model.train()
        if monitor is not None:
            monitor.start_epoch(epoch + 1, lr)
        negative_batches = iter(negative_loader) if negative_loader is not None else None
        idd_batches = iter(idd_loader) if idd_loader is not None else None
        with tqdm(train_loader, disable=not data.verbose, desc="Training") as batches:
            for batch_index, (_, images, targets) in enumerate(batches, start=1):
                images = images.to(device, non_blocking=True)
                labels = tuple(target.to(device, non_blocking=True) for target in targets)
                # Avoid specializing a second graph for the short final batch.
                compiled_batch = options.compile and global_step > first_step and images.shape[0] == full_batch
                compute = objective.compiled if compiled_batch else objective
                extra = None
                if negative_batches is not None:
                    photo, mask = next(negative_batches)
                    extra = photo.to(device, non_blocking=True), mask.to(device, non_blocking=True)
                idd = None
                if idd_batches is not None:
                    photo, road = next(idd_batches)
                    idd = photo.to(device, non_blocking=True), road.to(device, non_blocking=True)
                loss, losses = compute(images, labels, extra, idd)
                scaler.scale(loss).backward()
                show_loss = data.verbose and (
                    (global_step + 1) % options.log_interval == 0 or batch_index == len(train_loader)
                )
                if compiled_batch and ema is not None and (monitor is not None or show_loss):
                    # Keep logging values alive across the compiled EMA update.
                    losses = losses.clone()
                if monitor is not None and monitor.sample_update:
                    scaler.unscale_(optimizer)
                    monitor.before_update(optimizer.param_groups[0]["params"])
                scaler.step(optimizer)
                scaler.update()
                if ema is not None:
                    ema.update()
                global_step += 1
                if monitor is not None:
                    monitor.after_update(losses, images.shape[0])
                if show_loss:
                    total, focal, tversky = losses.tolist()
                    batches.set_postfix(focal=focal, tversky=tversky, loss=total)
                optimizer.zero_grad(set_to_none=not options.compile)
                del images, targets, labels, losses, loss

        if monitor is not None:
            monitor.end_epoch()
        export_model = ema.model if ema is not None else model
        validation = evaluate(export_model, val_loader, data.task, data.verbose, monitor=monitor,
                              criterion=criterion, compile=options.compile)
        if monitor is not None:
            monitor.validation(validation)
        torch.save(export_model.state_dict(), options.save_dir / f"model_{epoch}.pth")
        torch.save({
            "epoch": epoch + 1,
            "global_step": global_step,
            "tensorboard_run_id": run_id,
            "state_dict": model.state_dict(),
            "ema_state_dict": ema.model.state_dict() if ema is not None else None,
            "updates": int(ema.updates) if ema is not None else None,
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "lr": lr,
        }, options.save_dir / "checkpoint.pth.tar")
