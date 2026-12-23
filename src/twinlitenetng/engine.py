import math
from contextlib import ExitStack
from copy import deepcopy
from dataclasses import dataclass, replace
from pathlib import Path
from time import time_ns
from typing import TYPE_CHECKING, Literal

import torch
from torch import Tensor, nn
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

from .bdd100k import BDD100K, RawBDD100K
from .culane import CULane, RawCULane
from .data import PAD_ROWS, collate_raw, prepare_cuda_batch
from .losses import SegmentationLoss
from .model import SingleLiteNetPlus, TwinLiteNetPlus
from .settings import Hyperparameters, TaskSelection, selected_tasks


if TYPE_CHECKING:
    from .monitor import TrainingMonitor


type ValidationDataset = Literal["BDD100K", "CULane"]
VALIDATION_LOSS_TAG = {"BDD100K": "Validation/BDD100K_Loss", "CULane": "Validation/CULane_LL_Loss"}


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

    def __init__(self, dataset, device: torch.device, hyp: Hyperparameters, training: bool, **kwargs) -> None:
        super().__init__(dataset, **kwargs)
        self.device, self.hyp, self.training = device, hyp, training

    def __iter__(self):
        for batch in super().__iter__():
            yield prepare_cuda_batch(batch, self.device, self.hyp, self.training)


@dataclass(frozen=True, slots=True)
class DataOptions:
    root: Path
    batch_size: int
    workers: int
    task: TaskSelection
    verbose: bool

    @property
    def culane_root(self) -> Path:
        return self.root.resolve().parent / "culane"

    def loader(self, split: str, hyp: Hyperparameters, device: torch.device, *, cuda_transforms: bool = False) -> DataLoader:
        training = split == "train"
        bdd = RawBDD100K if cuda_transforms else BDD100K
        dataset = bdd(self.root, split, self.task, hyp)
        if training and self.task != "DA":
            culane = RawCULane if cuda_transforms else CULane
            dataset = ConcatDataset((dataset, culane(self.culane_root, split, self.task, hyp)))
        return self._loader(dataset, hyp, device, training=training, cuda_transforms=cuda_transforms)

    def validation_loaders(
        self, hyp: Hyperparameters, device: torch.device, *, cuda_transforms: bool = False,
    ) -> dict[ValidationDataset, DataLoader]:
        loaders: dict[ValidationDataset, DataLoader] = {
            "BDD100K": self.loader("val", hyp, device, cuda_transforms=cuda_transforms),
        }
        if self.task != "DA":
            culane = RawCULane if cuda_transforms else CULane
            loaders["CULane"] = self._loader(
                culane(self.culane_root, "val", "LL", hyp), hyp, device, training=False, cuda_transforms=cuda_transforms,
            )
        return loaders

    def _loader(self, dataset, hyp: Hyperparameters, device: torch.device, *, training: bool, cuda_transforms: bool) -> DataLoader:
        if cuda_transforms:
            return CUDABatches(
                dataset, device, hyp, training,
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
    dataset: ValidationDataset = "BDD100K",
    monitor: TrainingMonitor | None = None, criterion: SegmentationLoss | None = None,
) -> tuple[dict[str, Tensor], int]:
    model.eval()
    tasks = selected_tasks(task)
    lane_index = tasks.index("LL") if dataset == "CULane" else None
    if lane_index is not None:
        tasks = ("LL",)
    # Keep the original batch-weighted metrics so evaluation remains comparable.
    device = next(model.parameters()).device
    totals = torch.zeros(len(tasks), 3, dtype=torch.float64, device=device)
    loss_total = totals.new_zeros(()) if monitor is not None else None
    seen = 0
    for _, images, targets in tqdm(loader, disable=not verbose, desc=f"Evaluating {dataset}"):
        predictions = as_heads(model(prepare_input(images, model)))
        if lane_index is not None:
            predictions = (predictions[lane_index],)
        count = images.shape[0]
        labels = tuple(target.to(device, non_blocking=True) for target in targets)
        if loss_total is not None:
            assert monitor is not None and criterion is not None
            focal, tversky = criterion(predictions, labels)
            loss_total.add_(focal + tversky, alpha=count)
            if seen == 0 and dataset == "BDD100K":
                monitor.images(images, predictions, labels)
        for i, (head, prediction, target) in enumerate(zip(tasks, predictions, labels, strict=True)):
            predicted = prediction[:, :, PAD_ROWS:-PAD_ROWS].argmax(dim=1)
            actual = target.argmax(dim=1)
            metrics = segmentation_metrics(predicted, actual, balanced=head == "LL" or task != "both")
            totals[i] += count * metrics
        seen += count
    means = totals / seen
    metrics = {}
    if loss_total is not None:
        metrics[VALIDATION_LOSS_TAG[dataset]] = loss_total / seen
        for head, (accuracy, iou, miou) in zip(tasks, means, strict=True):
            if head == "DA":
                metrics["Validation/DA_mIoU"] = miou
            else:
                name = "CULane_LL" if dataset == "CULane" else "LL"
                metrics.update({f"Validation/{name}_Accuracy": accuracy, f"Validation/{name}_IoU": iou})
    for head, (accuracy, iou, miou) in zip(tasks, means.tolist(), strict=True):
        if head == "DA":
            print(f"{dataset} Drivable Area: mIoU({miou:.3f})")
        else:
            print(f"{dataset} Lane Line: Acc({accuracy:.3f}) IoU({iou:.3f})")
    return metrics, seen


def train(options: TrainingOptions, hyp: Hyperparameters) -> None:
    if options.compile is None:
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
    train_loader = data.loader("train", hyp, device, cuda_transforms=options.compile)
    val_loaders = data.validation_loaders(hyp, device, cuda_transforms=options.compile)
    from .training import CompiledMuon, MatrixMuon, TrainingObjective, split_parameters

    mixed = isinstance(train_loader.dataset, ConcatDataset)
    if mixed:
        bdd, culane = train_loader.dataset.datasets
        print(f"Training images: BDD100K {len(bdd):,} + CULane {len(culane):,} | {len(train_loader):,} steps/epoch")
    criterion = SegmentationLoss(hyp, data.task, ignore_missing_da=mixed and data.task == "both").to(device)
    objective = TrainingObjective(model, criterion)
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
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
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
    culane_criterion = SegmentationLoss(hyp, "LL").to(device) if monitor is not None and "CULane" in val_loaders else None
    options.save_dir.mkdir(parents=True, exist_ok=True)

    # Keep one scalar address across epochs so Dynamo does not specialize on each LR.
    muon_lr = torch.tensor(hyp.lr, device=device) if options.compile else None

    # The first eager backward allocates gradients outside CUDA graph storage.
    first_step = global_step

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
                # Avoid specializing a second graph for the short final batch.
                compiled_batch = options.compile and global_step > first_step and images.shape[0] == full_batch
                compute = objective.compiled if compiled_batch else objective
                focal, tversky, loss = compute(images, labels)
                scaler.scale(loss).backward()
                if compiled_batch and (monitor is not None or data.verbose):
                    # Keep logging values alive across the compiled optimizer calls.
                    focal, tversky, loss = torch.stack((focal, tversky, loss.detach())).unbind()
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
                for optimizer in optimizers.values():
                    optimizer.zero_grad(set_to_none=not options.compile)
                del images, targets, labels, focal, tversky, loss

        if monitor is not None:
            monitor.end_epoch()
        export_model = ema.model if ema is not None else model
        validation = {}
        weighted_losses, sample_count = [], 0
        for dataset, loader in val_loaders.items():
            val_criterion = culane_criterion if dataset == "CULane" else criterion
            metrics, seen = evaluate(
                export_model, loader, data.task, data.verbose, dataset=dataset, monitor=monitor, criterion=val_criterion,
            )
            if monitor is not None:
                validation.update(metrics)
                weighted_losses.append(metrics[VALIDATION_LOSS_TAG[dataset]] * seen)
                sample_count += seen
        if monitor is not None:
            validation["Validation/Loss"] = torch.stack(weighted_losses).sum() / sample_count
            monitor.validation(validation)
        torch.save(export_model.state_dict(), options.save_dir / f"model_{epoch}.pth")
        torch.save({
            "epoch": epoch + 1,
            "global_step": global_step,
            "tensorboard_run_id": run_id,
            "state_dict": model.state_dict(),
            "ema_state_dict": ema.model.state_dict() if ema is not None else None,
            "updates": int(ema.updates) if ema is not None else None,
            "muon_layout": "kernel_rows_v1",
            "optimizers": {name: optimizer.state_dict() for name, optimizer in optimizers.items()},
            "scaler": scaler.state_dict(),
            "lr": lr,
        }, options.save_dir / "checkpoint.pth.tar")
